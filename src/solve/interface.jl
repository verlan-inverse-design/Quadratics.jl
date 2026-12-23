# Solving with A and checking its definiteness (developer notes §6 for the
# direct methods, §7 for the iterative ones). The types are in src/types.jl.
#
# For a quadratic q(x) = c + 2 Re(bᴴx) − xᴴAx with A = D + Ξ + UCUᴴ:
#
#   solve(q)           the stationary point x⊛ = A⁻¹(b − UCβ), the maximizer
#                      of q when A ≻ 0;
#   solve(q, W)        A⁻¹W, the fields yₖ = A⁻¹wₖ of the wall sources wₖ;
#   definiteCheck(q)   the minimum eigenvalue of A and its eigenvector (q is
#                      concave exactly when A ⪰ 0; the eigenvector is the
#                      wall direction, the candidate wall source).
#
# Each has direct methods, which use the structure of A and are the ground
# truth, and iterative methods, which touch A only through `applyA!` and so
# carry over to rule parts. Methods and their tolerances are explicit
# arguments, and every result carries its certificates. Throughout, ‖A‖
# means `normBound(q)`.
#
# With couplings, the direct methods work in the factor basis of the
# pointwise part P = D + Ξ: for each shift σ they need, they factor
# P − σ = T D_T Tᴴ (src/pointwise.jl), and in z = Tᴴx the quadratic is again
# diagonal plus factored, with D_T for D − σ and T⁻¹E_gU_g for U_g on the
# closure of supp(g), so everything below applies to it unchanged. Results
# map back by x = T⁻ᴴz, and the certificates are computed on the raw q in x.
# The iterative methods stay in x and use the factorization only in their
# preconditioners.
#
# Everything of size n stays on the device and is handled with broadcasts,
# reductions, gathers and products. What goes to the host is small: the r × r
# cores, the bordered systems of order |S| + r, the projected matrices of
# Rayleigh–Ritz, and one scalar per column.

# This file holds the entry points and the checks they share; the
# methods' options are in methods.jl, the direct methods in direct.jl,
# compression.jl and bordered.jl, the iterative ones in iterative.jl, the
# solve of given columns by the energy split (a Lagrangian's Hessian's) in
# hessian.jl and the helpers they share in helpers.jl.

# =============================================================================
# Entry points
# =============================================================================

"""
    solve(q; method = DirectSolve(eltype(q)), workspace = Workspace(),
          deflation = nothing, plan = nothing, wall = nothing)
    solve(q, W; method, workspace, deflation, plan, wall)

`solve(q)` is the stationary point x⊛ = A⁻¹(b − UCβ) of q, its maximizer when
A ≻ 0; `solve(q, W)` is A⁻¹W, the fields yₖ = A⁻¹wₖ of the wall sources wₖ,
the columns of `W` (a vector or a matrix). Returns a [`SolveResult`](@ref),
the solution with its certificates; `q` is not modified. See
[`DirectSolve`](@ref) and [`ConjugateGradient`](@ref); pass a
[`Workspace`](@ref) to reuse storage across calls. The solution lives on the
quadratic's device, and a `W` elsewhere is copied there, with a warning.
`solve` is [`solve!`](@ref) into new arrays. Where q is held to equalities
beside rule parts, which the direct solve refuses, the default method is
`ConjugateGradient(eltype(q))` (developer notes §7, "Equalities by
products").

`deflation`, a vector or an n × k matrix, names directions for
[`ConjugateGradient`](@ref) to deflate: the
near-null space of A, such as the fields of the wall sources at a nearby
point (developer notes §7). It changes how fast the iteration converges, not
what it converges to, except that a direction of negative curvature among
them ends the solve as the iteration's own would; the direct methods ignore
it. One elsewhere than the quadratic is copied there, with a warning.

`plan`, a [`BlockPlan`](@ref) of q's structure ([`blockPlan`](@ref)), says
how the direct methods split q's blocks into chunks; a call without one
makes one. Conjugate gradients take it only for ‖A‖ ([`normBound`](@ref),
whose factored term goes by the plan's chunks), sparing a plan of their own.

`wall`, a vector or an n × K matrix, names the wall's span, the near-null
space of A, such as the span of the wall sources' fields at a nearby point,
for [`DirectSolve`](@ref) to eliminate: it solves A held to the span's
complement, Zᴴx = 0 for an orthonormal basis Z of its columns, as it holds
equalities, a system that keeps A's conditioning but the wall's, and takes
the span by its K × K Schur complement, formed and diagonalized in the
extended precision;
its counts, `negativeCount` and the status, add the Schur complement's
inertia, certified, to the complement's (developer notes §6, "The wall's
span eliminated"). Near the wall the solution is then accurate to the
rounding of A where the structured path alone can lose it, for any span
that leaves no near-null direction in its complement: the elimination is
exact, so the columns need not be the wall's own (nor orthonormal, but
independent), and its refinement steps correct the complement's part alone.
A quadratic held to equalities takes the span on S: the columns are
projected onto S's directions, where one that the equalities' columns span
is refused. It is refused with rule parts.

[`ConjugateGradient`](@ref) takes the span too, and eliminates it as the
direct solve does, its complement by products (developer notes §7, "The
wall's span by products"): the iteration runs on A held to the span's
complement, whose spectrum lies above the wall's whatever the span's
accuracy, and the span's part comes from the same Schur complement, from
one solve of the span's fields on the complement, K columns more. Its
result's `details.wall` holds the span's rank, the Schur complement's
eigenvalues θ, that solve's status, residual, iterations and products
(`spanSolve`), and what it left of the span's coupling to its complement
(`coupling`). A negative θ is a negative curvature of A, with its
direction: the status is then `:negativeCurvature`.
"""
function solve(q::Quadratic; method::SolveMethod = _defaultSolveMethod(q),
               workspace::Workspace = Workspace(),
               deflation::Union{Nothing, AbstractVecOrMat} = nothing,
               plan::Union{Nothing, BlockPlan} = nothing,
               wall::Union{Nothing, AbstractVecOrMat} = nothing)::SolveResult
    return _solveEntry(q, nothing, method, workspace, deflation, plan, wall)
end

function solve(q::Quadratic, W::AbstractVecOrMat;
               method::SolveMethod = _defaultSolveMethod(q),
               workspace::Workspace = Workspace(),
               deflation::Union{Nothing, AbstractVecOrMat} = nothing,
               plan::Union{Nothing, BlockPlan} = nothing,
               wall::Union{Nothing, AbstractVecOrMat} = nothing)::SolveResult
    return _solveEntry(q, W, method, workspace, deflation, plan, wall)
end

"""
    solve!(x, q; method = DirectSolve(eltype(q)), workspace = Workspace(),
           deflation = nothing, plan = nothing, wall = nothing)
    solve!(Y, q, W; method, workspace, deflation, plan, wall)
    solve!(x, Y, q, W; method, workspace, deflation, plan, wall)

[`solve`](@ref) into the caller's arrays: `solve!(x, q)` writes x⊛ into the
vector `x` and `solve!(Y, q, W)` writes A⁻¹W into `Y`, of the shape of `W`,
each returning its [`SolveResult`](@ref); `solve!(x, Y, q, W)` does both from
one setup and returns the pair `(stationary, fields)`. The `x` of every
result is the caller's array, and the results are bit for bit those of
`solve(q)` and `solve(q, W)`.

The combined call builds once what both solves need: for the direct solve,
the compression, the factorization of the pointwise part, the partition, the
bordered system and the counts (so the two results share `negativeCount`,
the status and `factorizationError`), each right-hand side keeping its own
refinement; for conjugate gradients, the preconditioner and its
factorization, the two solves running one after the other.

The arrays must have the solution's element type, `eltype(q)` for x⊛ and
`promote_type(eltype(q), eltype(W))` for the fields, and share no memory
with each other, with `W`, or with the linear part or the diagonal of `q`.
They should live on the quadratic's device: an array elsewhere receives a
copy of the solution, formed there, with a warning.
"""
function solve!(x::AbstractVector, q::Quadratic;
                method::SolveMethod = _defaultSolveMethod(q),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing
                )::SolveResult
    return _solveEntry!(x, nothing, q, nothing, method, workspace, deflation,
                        plan, wall)
end

function solve!(Y::AbstractVecOrMat, q::Quadratic, W::AbstractVecOrMat;
                method::SolveMethod = _defaultSolveMethod(q),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing
                )::SolveResult
    return _solveEntry!(nothing, Y, q, W, method, workspace, deflation, plan,
                        wall)
end

function solve!(x::AbstractVector, Y::AbstractVecOrMat, q::Quadratic,
                W::AbstractVecOrMat;
                method::SolveMethod = _defaultSolveMethod(q),
                workspace::Workspace = Workspace(),
                deflation::Union{Nothing, AbstractVecOrMat} = nothing,
                plan::Union{Nothing, BlockPlan} = nothing,
                wall::Union{Nothing, AbstractVecOrMat} = nothing
                )::Tuple{SolveResult, SolveResult}
    return _solveEntry!(x, Y, q, W, method, workspace, deflation, plan, wall)
end

"""
    definiteCheck(q; method, warmStart = nothing, rng = Xoshiro(0),
                  workspace = Workspace(), plan = nothing, wall = nothing)

The minimum eigenvalue of A and a unit eigenvector, with the convention that
a positive definite A has positive eigenvalues (q is concave exactly when
A ⪰ 0). The eigenvector is the wall direction, the candidate wall source.
Returns an [`EigenResult`](@ref); see [`DirectEigen`](@ref),
[`PreconditionedLanczos`](@ref) and [`InertiaCount`](@ref). The default
`method` follows q's structure: `DirectEigen(eltype(q))`, whose counts need a
factorization of every rule, or where a rule is known only by its products,
or on a mixed quadratic factors proper parameters only where its reduced
parameter is improper, [`CertifiedDavidson`](@ref)`(eltype(q))`, certified
both ways from products (developer notes §11, "Defaults by structure" and
"The routes").

`warmStart` is a vector or a block of vectors (e.g. `[x⊛ Y]`) that the
iterative method starts from, filled up with random vectors from `rng` to the
block size (a larger block is first reduced by Rayleigh–Ritz); the direct
method starts inverse iteration from a random vector and ignores it. A
[`Workspace`](@ref) reuses storage across calls. The eigenvector lives on the
quadratic's device, and a warm start elsewhere is copied there, with a
warning. `plan`, a [`BlockPlan`](@ref) of q's structure, says how the
direct methods ([`DirectEigen`](@ref), [`InertiaCount`](@ref)) split q's
blocks into chunks; a call without one makes one, and the other methods
ignore it. `wall` names the wall's span for the direct methods to
eliminate, as for [`solve`](@ref): each count below μ is the count of the
complement's block below μ and the inertia of the span's Schur complement
at μ, certified (Haynsworth), so that a bracket resolves λ_min at the wall
where the structured counts alone cannot; `DirectEigen` searches on those
counts from the span's Rayleigh–Ritz value, and its vector is the
eigenvector that the Schur complement gives, or the one its search found
outside the span. [`WallComplement`](@ref) takes it too, by products: a
check of A held to the span's complement and the span's Schur complement
from solves there; the other methods ignore it.
"""
function definiteCheck(q::Quadratic;
                       method::EigenMethod = _defaultEigenMethod(q),
                       warmStart = nothing, rng::AbstractRNG = Xoshiro(0),
                       workspace::Workspace = Workspace(),
                       plan::Union{Nothing, BlockPlan} = nothing,
                       wall::Union{Nothing, AbstractVecOrMat} = nothing
                       )::EigenResult
    if isMixed(q)
        R = _realification(q)
        return definiteCheck(R; method, warmStart, rng, workspace, wall,
                             plan = _mixedPlan(q, R, plan, method))
    end
    return _checkedDefiniteCheck(q, method, warmStart, rng, workspace, nothing;
                                 plan,
                                 _wallKeyword(q, method, wall,
                                              "definiteCheck")...)
end

"""
    definiteCheck!(w, q; method, warmStart = nothing, rng = Xoshiro(0),
                   workspace = Workspace(), plan = nothing, wall = nothing)

[`definiteCheck`](@ref) with the unit eigenvector written into the caller's
vector `w`, of length n and element type `eltype(q)`, and returned as the
result's `w`; the result is otherwise that of `definiteCheck`, bit for bit.
`w` may be part of the warm start, which is read first. On another device
than the quadratic, `w` receives a copy, with a warning.
"""
function definiteCheck!(w::AbstractVector, q::Quadratic;
                        method::EigenMethod = _defaultEigenMethod(q),
                        warmStart = nothing, rng::AbstractRNG = Xoshiro(0),
                        workspace::Workspace = Workspace(),
                        plan::Union{Nothing, BlockPlan} = nothing,
                        wall::Union{Nothing, AbstractVecOrMat} = nothing
                        )::EigenResult
    if isMixed(q)
        R = _realification(q)
        return definiteCheck!(w, R; method, warmStart, rng, workspace, wall,
                              plan = _mixedPlan(q, R, plan, method))
    end
    return _definiteCheckInto!(w, q, method, warmStart, rng, workspace,
                               nothing; plan,
                               _wallKeyword(q, method, wall,
                                            "definiteCheck!")...)
end

# =============================================================================
# Helpers
# =============================================================================

# The body of solve(q) (`W === nothing`) and of solve(q, W): the checks, in
# the order of what they refuse, and the solve into a new array on the
# quadratic's device. A mixed quadratic is solved on its realification
# (src/mixed.jl), whose vectors are its own, by q's plan (`_mixedPlan`: its
# chunks' lenses).
function _solveEntry(q::Quadratic, W, method::SolveMethod,
                     workspace::Workspace, deflation, plan, wall)::SolveResult
    _checkRules(q, "solve")
    _checkEqualities(q, method, "solve")
    if W !== nothing
        size(W, 1) == q.n || throw(DimensionMismatch(
            "W has $(size(W, 1)) rows; expected n = $(q.n)"))
        _checkRealified(q, W)
    end
    if isMixed(q)
        R = _realification(q)
        return _solveEntry(R, W, method, workspace, deflation,
                           _mixedPlan(q, R, plan, method), wall)
    end
    W === nothing || (W = _matchDevice(_deviceArray(q), W, "solve", "W"))
    deflation = _checkDeflation(q, deflation, "solve")
    X = W === nothing ? similar(_prototype(q), eltype(q), q.n) :
        similar(W, promote_type(eltype(q), eltype(W)), size(W))
    return _solve!(method, q, X, W, workspace; deflation, plan,
                   _wallKeyword(q, method, wall, "solve")...)
end

# The body of solve! in its three forms: x⊛ into `x` and the fields of `W`
# into `Y`, either of them nothing for no such solve (and W nothing
# without fields), as the direct solves take them (`_directSolves!`); with
# both, from one setup (`_solveBoth!`). The checks, a mixed quadratic's
# realification as for solve, and the solves into the caller's arrays
# (`_intoCallerArrays`). `kept`: what a caller keeps of conjugate
# gradients' set-up of q from one call to the next (`_CGKept`; a
# Lagrangian's evaluation slot's solves), or nothing.
function _solveEntry!(x, Y, q::Quadratic, W, method::SolveMethod,
                      workspace::Workspace, deflation, plan, wall;
                      kept = nothing
                      )::Union{SolveResult, Tuple{SolveResult, SolveResult}}
    _checkRules(q, "solve!")
    _checkEqualities(q, method, "solve!")
    if isMixed(q)
        W === nothing || _checkRealified(q, W)
        R = _realification(q)
        return _solveEntry!(x, Y, R, W, method, workspace, deflation,
                            _mixedPlan(q, R, plan, method), wall)
    end
    x === nothing || _checkSolution(q, x, nothing, "x")
    Y === nothing || _checkSolution(q, Y, W, "Y")
    outputs = Y === nothing ? (x,) : x === nothing ? (Y,) : (x, Y)
    _checkUnaliased(q, W, outputs...)
    W === nothing || (W = _matchDevice(_deviceArray(q), W, "solve!", "W"))
    deflation = _checkDeflation(q, deflation, "solve!")
    keyword = merge(_wallKeyword(q, method, wall, "solve!"),
                    _keptKeyword(method, kept))
    return _intoCallerArrays(q, "solve!", outputs...) do X...
        length(X) == 2 ?
            _solveBoth!(method, q, X..., W, workspace; deflation, plan,
                        keyword...) :
            _solve!(method, q, X..., W, workspace; deflation, plan,
                    keyword...)
    end
end

# Whether a method holds a quadratic's equalities (`Equalities`): its solve
# or check is then the one on S = {x : Fᴴx + φ = 0}, with its certificates
# stated there (developer notes §2, "Equalities").
_holdsEqualities(::SolveMethod)::Bool = false
_holdsEqualities(::EigenMethod)::Bool = false
_holdsEqualities(::Union{DirectSolve, DirectEigen, InertiaCount})::Bool = true
# (The iterative methods, through the restricted quadratic:
# src/solve/restricted.jl.)
_holdsEqualities(::Union{ConjugateGradient, PreconditionedLanczos,
                         SplitLanczos, CarriedSplit})::Bool = true
# (The check on the wall's complement, through its inner check; with the
# wall's span, a quadratic with equalities of its own takes it on S:
# src/wallComplement.jl.)
_holdsEqualities(method::WallComplement)::Bool =
    _holdsEqualities(method.inner)

# Beside rule parts, the methods that hold equalities by products: their
# restricted quadratic keeps the rule terms as they are, its correction
# taking their products with the equalities' columns
# (src/solve/restricted.jl), and each runs on it as on any quadratic with
# rule parts. The direct methods' systems of rule parts do not hold the
# columns.
_holdsEqualitiesBesideRules(::Any)::Bool = false
_holdsEqualitiesBesideRules(::Union{ConjugateGradient, PreconditionedLanczos,
                                    SplitLanczos, CarriedSplit})::Bool = true
_holdsEqualitiesBesideRules(method::WallComplement)::Bool =
    _holdsEqualitiesBesideRules(method.inner)

# A quadratic with equalities is solved or checked by a method that holds
# them, or refused: no method treats it as the quadratic without them.
function _checkEqualities(q::Quadratic, method,
                          operation::String)::Nothing
    _hasEqualities(q) || return nothing
    _holdsEqualities(method) || throw(ArgumentError(
        "$operation: the quadratic is held to $(equalityCount(q)) " *
        "equalities (Equalities), which $(nameof(typeof(method))) does " *
        "not hold; use a method that holds them (the manual lists them)"))
    (q.rules === nothing || _holdsEqualitiesBesideRules(method)) ||
        throw(ArgumentError(
            "$operation: $(nameof(typeof(method))) does not hold equalities " *
            "(Equalities) on a quadratic with rule parts; ConjugateGradient " *
            "and the Lanczos checks hold them, by products"))
    return nothing
end

# The checks of the methods' options.
function _checkNonnegative(; fields...)::Nothing
    for (name, value) in fields
        value >= 0 || throw(ArgumentError(
            "$name must be nonnegative; got $value"))
    end
end

# A preconditioner's name: :none or :diagonal, and :auto where `auto`
# (conjugate gradients').
_checkPreconditioner(kind::Symbol; auto::Bool = false)::Bool =
    kind in (:none, :diagonal) || (auto && kind === :auto) ||
    throw(ArgumentError(
        "preconditioner must be " * (auto ? ":auto, " : "") *
        ":none or :diagonal; got :$kind"))

# How a preconditioner meets a quadratic's equalities (`heldPreconditioner`
# of `ConjugateGradient`): as it is, held to their directions, or projected
# onto them.
_checkHeldPreconditioner(kind::Symbol)::Bool =
    kind in (:asIs, :restricted, :projected) ||
    throw(ArgumentError(
        "heldPreconditioner must be :asIs, :restricted or :projected; " *
        "got :$kind"))

# The columns of the factored part that a preconditioner keeps
# (`preconditionerColumns` of `ConjugateGradient`): none, the positive ones,
# the stiff ones, or a number of them.
_checkPreconditionerColumns(columns::Symbol)::Bool =
    columns in (:none, :positive, :stiff) ||
    throw(ArgumentError(
        "preconditionerColumns must be :none, :positive, :stiff or a " *
        "number of columns; got :$columns"))
_checkPreconditionerColumns(columns::Integer)::Bool =
    columns >= 0 || throw(ArgumentError(
        "preconditionerColumns is at least 0; got $columns"))

# The checks of an output of solve!: the solution's shape (x⊛ for
# W = nothing: a vector of length n; otherwise the shape of W) and element
# type.
function _checkSolution(q::Quadratic, X::AbstractVecOrMat, W,
                        name::String)::Nothing
    shape = W === nothing ? (q.n,) : size(W)
    W === nothing || size(W, 1) == q.n || throw(DimensionMismatch(
        "W has $(size(W, 1)) rows; expected n = $(q.n)"))
    size(X) == shape || throw(DimensionMismatch(
        "$name has size $(size(X)); the solution has size $shape"))
    T = W === nothing ? eltype(q) : promote_type(eltype(q), eltype(W))
    eltype(X) == T || throw(ArgumentError(
        "$name has element type $(eltype(X)); the solution has $T"))
    return nothing
end

# The wall's span as the keyword a method takes (`_checkWall`): the direct
# methods' (DirectSolve, DirectEigen, InertiaCount), conjugate gradients'
# and the check on the wall's complement's (`WallComplement`), which
# eliminate it, and none for the others, which ignore it.
_wallKeyword(q::Quadratic, method, wall, operation::String)::NamedTuple =
    wall === nothing || !_takesWall(method) ? (;) :
    (; wall = _checkWall(q, wall, operation, method))

# Whether a method takes the wall's span (`wall`).
_takesWall(method)::Bool =
    method isa Union{DirectSolve, DirectEigen, InertiaCount,
                     ConjugateGradient, WallComplement}

# A deflation space for solve and solve! (`deflation`): nothing, or n rows,
# on the quadratic's device (copied there, with a warning, from elsewhere),
# as an n × k matrix.
function _checkDeflation(q::Quadratic, deflation, operation::String
                         )::Union{Nothing, AbstractMatrix}
    deflation === nothing && return nothing
    size(deflation, 1) == q.n || throw(DimensionMismatch(
        "deflation has $(size(deflation, 1)) rows; expected n = $(q.n)"))
    deflation = _matchDevice(_deviceArray(q), deflation, operation,
                             "deflation")
    return deflation isa AbstractVector ? reshape(deflation, :, 1) :
                                          deflation
end

# The outputs of solve! must not share memory with each other, with the wall
# sources W, or with the parts of q that the solve reads as right-hand sides.
function _checkUnaliased(q::Quadratic, W, outputs::AbstractArray...)::Nothing
    read = Any[W, q.b, q.D === nothing ? nothing : q.D.diag]
    foreach(part -> push!(read, part.d, part.o), something(q.offsets, ()))
    for (i, X) in enumerate(outputs)
        any(other -> other !== nothing && Base.mightalias(X, other), read) &&
            throw(ArgumentError(
                "an output of solve! shares memory with W or with the " *
                "quadratic"))
        any(j -> Base.mightalias(X, outputs[j]), 1:i-1) && throw(ArgumentError(
            "the outputs of solve! share memory"))
    end
    return nothing
end

# Run `solveInto` (outputs → results) on the quadratic's device: into the
# caller's arrays when they live there, and otherwise into arrays there,
# copied into the caller's afterwards (with a warning), the results then
# naming the caller's arrays.
function _intoCallerArrays(solveInto, q::Quadratic, operation::String,
                           outputs::AbstractArray...
                           )::Union{SolveResult, Tuple}
    like = _deviceArray(q)
    (like === nothing || all(X -> _sameDevice(like, X), outputs)) &&
        return solveInto(outputs...)
    elsewhere = first(X for X in outputs if !_sameDevice(like, X))
    _warnDeviceCopy(
        operation,
        "an output is on $(_deviceName(elsewhere)) but the quadratic is on " *
        "$(_deviceName(like)), so the solution is formed there and copied")
    inner = map(X -> _sameDevice(like, X) ? X : _similarOnDeviceOf(like, X),
                outputs)
    results = solveInto(inner...)
    for (X, Xinner) in zip(outputs, inner)
        X === Xinner || copyto!(X, _onDeviceOf(X, Xinner))
    end
    return results isa SolveResult ? _withSolution(results, only(outputs)) :
           Tuple(_withSolution(result, X)
                 for (result, X) in zip(results, outputs))
end

# definiteCheck and definiteCheck!, with their checks, for a direct method on
# `systems` from an earlier direct call at the same quadratic when given
# (`_ShiftedSystems(systems, method, workspace)`, the chunked setup of a
# block plan, whose chunks' systems the chunks' checks start from, or with
# the wall's span the span and the held quadratic's structure of a setup
# that eliminated it, `_WallStart`); built here when nothing, with what a
# caller keeps, `norms` and `keptGram`, when given.
function _checkedDefiniteCheck(q::Quadratic, method::EigenMethod, warmStart,
                               rng::AbstractRNG, workspace::Workspace,
                               systems;
                               plan::Union{Nothing, BlockPlan} = nothing,
                               norms = nothing, keptGram = nothing,
                               wall = nothing)::EigenResult
    _checkRules(q, "definiteCheck")
    _checkEqualities(q, method, "definiteCheck")
    q.n >= 1 || throw(ArgumentError("A is 0 × 0 and has no eigenvalues"))
    warmStart === nothing || size(warmStart, 1) == q.n ||
        throw(DimensionMismatch(
            "the warm start has $(size(warmStart, 1)) rows; expected " *
            "n = $(q.n)"))
    warmStart = _matchDevice(_deviceArray(q), warmStart, "definiteCheck",
                             "warmStart")
    # The check on the wall's complement, with the span or without it (the
    # inner check), on the restricted quadratic a caller keeps, if any.
    method isa WallComplement && return _wallComplementCheck(
        method, q, warmStart, rng, workspace, wall, systems)
    systems isa _ChunkedSetup &&
        return _chunkedCheck(method, q, systems.plan, rng, workspace, systems)
    systems isa _WallStart && return _wallCheck(method, q, systems, rng)
    # The direct methods follow the plan: by chunks, or through the shifted
    # systems of the whole quadratic; beyond their range, on the quadratic
    # rescaled by powers of two, the eigenvalues scaled back
    # (`_rangeExponents`).
    if systems === nothing && method isa Union{DirectEigen, InertiaCount}
        a, k = _rangeExponents(q)
        (iszero(a) && all(iszero, k)) || return _unscaled(
            _checkedDefiniteCheck(_rescaled(q, a, k), method, warmStart, rng,
                                  workspace, nothing; plan, wall), a)
        wall === nothing ||
            return _wallCheck(method, q, wall, rng, workspace, plan)
        plan = _planOf(q, plan)
        _isChunked(plan) &&
            return _chunkedCheck(method, q, plan, rng, workspace)
        systems = _ShiftedSystems(q, method, workspace, plan; norms,
                                  keptGram)
    end
    systems === nothing &&
        return _definiteCheck(method, q, warmStart, rng, workspace)
    return _definiteCheck(method, q, warmStart, rng, workspace, systems)
end

function _definiteCheckInto!(w::AbstractVector, q::Quadratic,
                             method::EigenMethod, warmStart, rng::AbstractRNG,
                             workspace::Workspace, systems;
                             plan::Union{Nothing, BlockPlan} = nothing,
                             norms = nothing, keptGram = nothing,
                             wall = nothing)::EigenResult
    length(w) == q.n || throw(DimensionMismatch(
        "w has length $(length(w)); expected n = $(q.n)"))
    eltype(w) == eltype(q) || throw(ArgumentError(
        "w has element type $(eltype(w)); the eigenvector has the " *
        "quadratic's, $(eltype(q))"))
    result = _checkedDefiniteCheck(q, method, warmStart, rng, workspace,
                                   systems; plan, norms, keptGram, wall)
    result.w === nothing && return result
    like = _deviceArray(q)
    like === nothing || _sameDevice(like, w) || _warnDeviceCopy(
        "definiteCheck!",
        "w is on $(_deviceName(w)) but the quadratic is on " *
        "$(_deviceName(like)), so the eigenvector is copied into w")
    copyto!(w, _sameDevice(w, result.w) ? result.w :
                                          _onDeviceOf(w, result.w))
    return _withEigenvector(result, w)
end

# A copy of a result with the named fields replaced, field by field (so
# that a field added to a result is kept too), as `_withFields` copies an
# options struct (src/qcqp/barrierModel.jl; a method's, `DirectSolve`'s
# among them): by the result's own constructor, its type following the new
# fields (a solution in another array, an eigenvalue in another scale).
function _withFields(result::Union{SolveResult, EigenResult}; changes...
                     )::Union{SolveResult, EigenResult}
    build = result isa SolveResult ? SolveResult : EigenResult
    return build((get(changes, name, getfield(result, name))
                  for name in fieldnames(typeof(result)))...)
end

# A result with another array holding the same solution (or eigenvector).
_withSolution(r::SolveResult, X)::SolveResult = _withFields(r; x = X)
_withEigenvector(r::EigenResult, w)::EigenResult = _withFields(r; w)

# A result with `iterations` and `products` more counted: the work of the
# stages or rounds around the solve or check that gave it.
_withCounts(r::Union{SolveResult, EigenResult}, iterations::Integer,
            products::Integer)::Union{SolveResult, EigenResult} =
    _withFields(r; iterations = r.iterations + iterations,
                products = r.products + products)
