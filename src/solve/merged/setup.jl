# The merged solve as a solve's setup (src/solve/setups.jl): what every
# right-hand side of a call shares, made on the quadratic as given, the
# solves from it with what a result reports, and what it answers of a
# setup's questions.

# The merged solves of one call from one setup: x⊛ into x and the fields of
# W into Y, either of them nothing for no such solve, as `_directSolves!`
# takes them, with the setup. Where the merged solve declines the
# quadratic, for the bordered systems to take it, why (`_mergedSetup`;
# :columns for columns that are not its to take, `_takesColumns`). `q`:
# the quadratic as it was given (the merged solve makes its own form on the
# columns' basis, so that no solved form is made for it); `wall`: the
# wall's span, checked, or nothing; `held`: what a caller keeps of the
# columns' factor from point to point, or nothing.
function _mergedSolves!(x, Y, q::Quadratic, W, method::DirectSolve,
                        workspace::Workspace; wall = nothing,
                        held::Union{Nothing, _HeldFactor} = nothing
                        )::Union{Symbol, Tuple}
    _takesColumns(q, W) || return :columns
    setup = _mergedSetup(method, q; wall, held)
    setup isa Symbol && return setup
    stationary = x === nothing ? nothing :
                 _directSolve!(x, setup, method, q, nothing, workspace)
    fields = Y === nothing ? nothing :
             _directSolve!(Y, setup, method, q, W, workspace)
    return stationary, fields, setup
end

# Whether the merged solve takes a quadratic: not where the caller's block
# plan splits it into chunks, and without a plan not where the package's
# own sets groups aside as a border (`blockPlan`, by its cost model of the
# structure: groups over many blocks, around chunks that would otherwise
# be apart). All of such a quadratic's columns are one factor over all its
# rows here, the rows times the square of all the columns, where the block
# path's work is the sum of its chunks' and a border's of the border's
# order. Blocks that nothing joins are no such case: they are the merged
# solve's own parts (`_splitPoint`). Without a group that reaches two
# blocks there is no border to offer, and no plan is made. (Held to
# equalities a quadratic has the whole path's plan whatever its structure:
# equalities over parts that would be apart without them are declined
# where the point is made, by the factor's own size, `_heldApart`.)
function _mergedTakes(q::Quadratic, plan::Union{Nothing, BlockPlan})::Bool
    plan === nothing || return !_isChunked(plan)
    (q.rules === nothing && q.lowRank !== nothing &&
     any(g -> length(_supportBlocks(q.layout, g.support)) > 1, q.lowRank)) ||
        return true
    return isempty(blockPlan(q).border)
end

# Whether the columns W of a solve are the merged solve's to take: none
# (the quadratic's own right-hand side), and those of the quadratic's
# element type or of one that it holds (real columns of a complex
# quadratic, a narrower precision's). The merged solve works in the
# quadratic's type: complex columns of a real quadratic and those of a
# wider precision go to the bordered systems, which solve in the promoted
# type.
_takesColumns(q::Quadratic, W)::Bool =
    W === nothing || promote_type(eltype(q), eltype(W)) === eltype(q)

# The merged solve's setup of q: its point (`_mergedPoint`) with the count
# and the status that it gives; where the merged solve declines, why:
# :eltype for an element type beyond the machine's floats (the small
# systems are solved in twice the working precision, which is a type of the
# hardware's or the package's double words only for those); :counts where
# the method asks for the status's counts and they leave it open
# (`_mergedStatus`: no eigenvalue certified within the window, and the
# status :singular for want of a count), since that status says nothing of
# the quadratic and the bordered systems may still decide it; and else what
# the point's making says (`_mergedPoint`). A pointwise part that is not
# finite is refused as the bordered systems refuse it (`_checkFinite`)
# before a point is made, and so are columns and cores where their Gram
# matrix is read (`_checkFiniteForm`), and a wall's span that they refuse
# (`_checkSpan`).
function _mergedSetup(method::DirectSolve, q::Quadratic; wall = nothing,
                      held::Union{Nothing, _HeldFactor} = nothing
                      )::Union{Symbol, _MergedSetup}
    eltype(q) <: _FaerTypes || return :eltype
    _checkFinite(_pointwiseNorm(q))
    _checkSpan(q, wall)
    # (The point's kind is known when it is made: what follows is compiled
    # for the point that arrives.)
    point = Base.inferencebarrier(_mergedPoint)(
        q; held, wall, amplification = method.amplification, method)
    point isa Symbol && return point
    working = _workingQuadratic(q)
    negativeCount, status, reformations =
        _mergedStatus(point, working, method; wall, held)
    status === :open && return :counts
    # (The span as it was named, in a copy, as a wall's setup keeps its
    # own: a caller's array may be written since, a slot's wall direction
    # by a check. The certificates' projector is that of the equalities'
    # columns made even, as the bordered systems' is, of the solved form:
    # of columns far down the range the Gram matrix is zero, and the
    # certificate of a solution that was right threw out of the solve.)
    return _MergedSetup(point, working, method,
                        Float64(_pointNormBound(point, working)),
                        _equalityProjector(_evenColumns(working)),
                        wall === nothing ? nothing : copy(wall),
                        negativeCount, status, reformations,
                        _factorColumns(point, working))
end

# The solve of one right-hand side from a merged setup, into Xout (a vector
# for x⊛ or a vector W, otherwise a matrix): the solve at the point with the
# method's rounds (`refinementSteps`), and the certificates of what it
# returns, taken as every solve's are, from the quadratic's own parts
# (`_solutionCertificates`). The status is the setup's, from its count,
# and :unsettled in place of :converged where the solution is left open
# (`_solutionOpen`); where a rule block is solved by iterations it is the
# residual's, as the bordered systems' is (`_residualStatus`); and
# :singular where the solution is not finite. `q`: the quadratic as given.
#
# A solution that the rounds leave open is handed on as the bordered
# systems' refinement hands on what it does not settle: it is the whole
# quadratic's in the extended type, where that costs little (`_handedOn!`),
# and `details` then has `refinement` beside `merged`, as theirs states
# such a solve: what cancelled, no rounds, and the outcome, :extended, or
# :unsettled where that type's own refinement did not settle it either.
function _directSolve!(Xout::AbstractVecOrMat, setup::_MergedSetup,
                       method::DirectSolve, q::Quadratic, W,
                       workspace::Workspace; projector = nothing,
                       given::Quadratic = q,
                       accuracy::Union{Nothing, Real} = nothing
                       )::SolveResult
    (; point, quadratic, negativeCount, status) = setup
    Wmatrix = _columns(quadratic, W)
    X = _asMatrix(Xout)
    taken, (_, residual, equalityError) =
        _settledSolve!(X, setup, method, Wmatrix, workspace)
    open = _solutionOpen(setup, method, residual, taken)
    details = (; merged = merge(point.done, taken))
    products = size(X, 2) + taken.products
    # (Compiled when a solve first comes to it: behind it is the whole
    # solve in the extended type, which few solves need.)
    handed = open ? Base.inferencebarrier(_handedOn!)(
        X, setup, method, q, Wmatrix)::Union{Nothing, NamedTuple} : nothing
    if handed !== nothing
        _, residual, equalityError = _solutionCertificates(
            quadratic, X, Wmatrix, setup.projector, setup.normA, workspace,
            :mergedErrors)
        products += size(X, 2)
        open = handed.outcome === :unsettled
        handed.counted === nothing ||
            ((; negativeCount, status) = handed.counted)
        refinement = (; cancellation = Float64(taken.cancellation),
                      rounds = 0, handed.outcome)
        details = merge(details, (; refinement))
    end
    return SolveResult(Xout,
                       _residualStatus(setup, method, residual, status, open),
                       residual, taken.rounds + taken.stored, products,
                       nothing, negativeCount,
                       _setupFactorizationError(setup),
                       _setupCoreRank(setup), equalityError,
                       _setupReformations(setup), details)
end

# The solutions X of a merged setup that its rounds leave open
# (`_solutionOpen`), for the right-hand sides W (nothing: q's own), as the
# whole quadratic's in the extended type, on the host, where that costs
# little (`_solvedInExtended`, the bordered systems' refinement's last
# resort, which solves and refines there as any solve of that type is, and
# hands on in its turn): into X, with the outcome, :extended or
# :unsettled, and the count taken there where the setup's is open. Nothing
# where it is not taken: without rounds asked for, with rule parts (whose
# errors the extended type does not reach), beside a wall's span (that
# solve would need the span's part made for it), for the cost, or where
# the extended solve breaks down or refuses the quadratic (it is the
# bordered systems' while the merged solve declines the wide types: a
# solution that is left open is not an error).
function _handedOn!(X::AbstractMatrix{T}, setup::_MergedSetup,
                    method::DirectSolve, q::Quadratic, W
                    )::Union{Nothing, NamedTuple} where {T}
    (method.refinementSteps > 0 && q.rules === nothing &&
     setup.span === nothing) || return nothing
    whole = try
        _solvedInExtended(method, setup, q, _movedTo(T[], q),
                          W === nothing ? nothing : Array(W), real(T))
    catch err
        err isa Union{SingularException, ArgumentError} || rethrow()
        nothing
    end
    whole === nothing && return nothing
    _copyColumns!(X, axes(X, 2), whole.X)
    return (; whole.outcome, whole.counted)
end

# The solve of a caller's columns from a merged setup, AZ = G (a Lagrangian's
# evaluation slot's, src/qcqp/slots.jl), reported as the split solve of the
# bordered systems reports its own (`_splitSolveCertified!`): the status
# :converged (:unsettled where the solution is left open, `_solutionOpen`;
# the residual's where a rule block is solved by iterations,
# `_residualStatus`), or :singular where the solution is not finite, and
# no count, the setup's being its own solve's. For a refinement's
# `correction`, G the errors of solutions, no round is taken, and with the
# wall's span the complement's part alone is solved (`_pointSolve`'s
# `complement`), as the bordered systems' correction is; its residual is
# then not that of a solve, and its status is :converged where it is
# finite.
function _mergedColumns!(Z::AbstractMatrix, setup::_MergedSetup,
                         method::DirectSolve, G::AbstractMatrix,
                         workspace::Workspace; correction::Bool = false
                         )::SolveResult
    (; point, quadratic) = setup
    columns = _columns(quadratic, G)
    if correction
        solved, taken = _pointSolve(point, quadratic, columns; rounds = 0,
                                    complement = true, workspace)
        Z .= _asMatrix(solved)
        _, residual, equalityError = _solutionCertificates(
            quadratic, Z, columns, setup.projector, setup.normA, workspace,
            :mergedErrors)
    else
        taken, (_, residual, equalityError) =
            _settledSolve!(Z, setup, method, columns, workspace)
    end
    status = correction ? (isfinite(residual) ? :converged : :singular) :
             _residualStatus(setup, method, residual, :converged,
                             _solutionOpen(setup, method, residual, taken))
    return SolveResult(Z, status, residual, taken.rounds + taken.stored,
                       size(Z, 2) + taken.products, nothing,
                       nothing, _setupZeroShiftError(setup), nothing,
                       equalityError, 0,
                       (; merged = merge(point.done, taken)))
end

# The status of a solve from a merged setup whose largest residual is
# `residual`: :singular where that is not finite; where the setup's solves
# are inexact, a rule block being solved by iterations, :converged for a
# residual of at most the method's `ruleTolerance` and :maxIterations
# beyond it, as the direct solve of the bordered systems reports such a
# solve (`_directSolve!`, src/solve/direct/solve.jl); and for any other
# setup `otherwise`, with :unsettled in place of :converged where the
# solution is left `open` (`_solutionOpen`), as the bordered systems'
# status is :unsettled where their refinement leaves one.
function _residualStatus(setup::_MergedSetup, method::DirectSolve,
                         residual::Real, otherwise::Symbol, open::Bool
                         )::Symbol
    isfinite(residual) || return :singular
    _setupInexact(setup) && return _inexactStatus(residual, method)
    return otherwise === :converged && open ? :unsettled : otherwise
end

# Whether a solve from a merged setup leaves a solution open, by its largest
# `residual` and what the point's solve `taken` reports. A residual above
# `_LOST` roundings shows a solution lost, as the bordered systems' solve
# reads one (src/solve/refinement.jl). And where rounds were asked for, a
# solution whose sum cancels is open where they leave more than as many
# roundings of it (`open`, `_pointRounds`): the residual is measured
# against the right-hand side, and of a solution that is small against it
# says nothing. Never where a rule block is solved by iterations, whose
# residual the method's `ruleTolerance` judges, nor of a solution that is
# not finite.
function _solutionOpen(setup::_MergedSetup, method::DirectSolve,
                       residual::Real, taken::NamedTuple)::Bool
    (isfinite(residual) && !_setupInexact(setup)) || return false
    lost = _LOST * eps(real(eltype(setup.quadratic)))
    return residual > lost || method.refinementSteps > 0 && taken.open > lost
end

# The solves of a merged setup for the right-hand sides `columns` (nothing:
# the quadratic's own), into X, with the method's rounds, and their
# certificates (`_solutionCertificates`). Where rounds were asked for and
# they leave a solution open (`_solutionOpen`), the rounds go on while they
# contract, `_EXTENDED_ROUNDS` at the most, as the refinement of the
# bordered systems' solve does in twice the working precision, and what
# they reach is kept where it is the better: of a solution that the
# residual shows lost, where its residual is the smaller; of one whose sum
# cancels, where less of it is left open at a residual that is not lost.
# Returns what the solves took and the certificates.
function _settledSolve!(X::AbstractMatrix, setup::_MergedSetup,
                        method::DirectSolve, columns, workspace::Workspace
                        )::Tuple
    (; point, quadratic) = setup
    certified()::Tuple = _solutionCertificates(
        quadratic, X, columns, setup.projector, setup.normA, workspace,
        :mergedErrors)
    solved, taken = _pointSolve(point, quadratic, columns;
                                rounds = method.refinementSteps, workspace)
    X .= _asMatrix(solved)
    certificates = certified()
    if 0 < method.refinementSteps < _EXTENDED_ROUNDS &&
       _solutionOpen(setup, method, certificates[2], taken)
        asked = copy(X)
        again, more = _pointSolve(point, quadratic, columns;
                                  rounds = _EXTENDED_ROUNDS, workspace)
        X .= _asMatrix(again)
        settled = certified()
        products = taken.products + more.products + size(X, 2)
        lost = _LOST * eps(real(eltype(quadratic)))
        better = certificates[2] > lost ? settled[2] < certificates[2] :
                 settled[2] <= lost && more.open < taken.open
        if better
            taken, certificates = merge(more, (; products)), settled
        else
            X .= asked
            taken = merge(taken, (; products))
        end
    end
    return taken, certificates
end

# The count of A's negative eigenvalues (on the equalities' subspace) that
# a merged setup reports, and its status. With the method's `statusCounts`
# they are the direct solve's own, by its rule (`_solveStatus`) on the
# point's certified counts (`_pointCounter`): the count below zero, and
# one more below the window's end, ∓`singularTolerance` times the
# diagonal's scale, that says whether an eigenvalue lies within the window
# (:singular), below it (:notConcave) or none below its upper end
# (:converged); where the count below zero is not certified, what the two
# others certify. A status that this rule gives as :singular for want of a
# count is :open here, for the setup to decline: :singular is the merged
# solve's own only where its counts certify an eigenvalue within the window
# (`_windowHeld`), as a definite check by these counts gives up a verdict
# that they leave open (`_countedVerdict`). Without, the status is
# :converged, which then says
# nothing of definiteness, and the count is taken only where it costs
# little or where it matters: the dense solve's certified count, and for
# any other point the certified count where the small systems' inertias
# find a negative eigenvalue; nothing otherwise.
#
# With rule parts no count is certified: with `statusCounts` the count is
# the one read from the border's small matrices and the rule's own count
# (`_pointCount`), and the status is the same rule's on such counts, as
# the bordered systems' of rule parts is (`_ruleStatus`). Where the rule
# gives no count (products alone, or a factorization that reports a
# perturbed pivot) there is none, and the status is :converged, as theirs
# is.
#
# Third, how many of the counts the dense solve in the wide type took over
# from the point's own certificate (`_tallied`): the merged solve's
# `reformations`.
function _mergedStatus(point, working::Quadratic, method::DirectSolve;
                       wall = nothing,
                       held::Union{Nothing, _HeldFactor} = nothing
                       )::Tuple{Union{Nothing, Int}, Symbol, Int}
    if _holdsRules(point)
        method.statusCounts || return nothing, :converged, 0
        found = _pointCount(point)
        found === nothing && return nothing, :converged, 0
        return _ruleStatus(found, point, working, method; wall, held)..., 0
    end
    if method.statusCounts
        counted, taken = _tallied(_pointCounter(
            point, working; amplification = method.amplification,
            limits = _mergedLimits(method)))
        window = real(eltype(working))(method.singularTolerance) *
                 _windowScale(working)
        # (Each count once: the rule and the window's check ask the same.)
        seen = Dict{typeof(window), _Count}()
        at(σ::Real)::_Count =
            get!(() -> counted(σ), seen, oftype(window, σ))
        negativeCount, status = _solveStatus(at(0), at, window)
        status === :singular && !_windowHeld(at, window) &&
            return nothing, :open, taken[]
        return negativeCount, status, taken[]
    end
    if !_countsCheaply(point)
        found = _pointCount(point)
        (found === nothing || found == 0) && return nothing, :converged, 0
    end
    counted = _pointCounter(point, working; limits = _mergedLimits(method))
    return _certainValue(counted(0)), :converged, 0
end
# The count and the status at a point with rule parts whose count below
# zero is `found`, by the direct solve's rule (`_solveStatus`) on counts
# that no certificate bounds: with a negative eigenvalue, :notConcave where
# one lies below the window and :singular where all lie in it; without,
# :converged where none lies below the window's upper end and :singular
# otherwise. The count below a window's end is that of the point of the
# quadratic less the shift (`_shiftedBy`), made as the point was (`wall`,
# `held`: the setup's), one point more for a status; the window is on the
# scale of the bordered systems' there (`_statusScale`). An eigenvalue
# within a rounding of zero is counted on either side of it, and the count
# at the window's end, far from every eigenvalue that the window holds, is
# not: so the count is reported where that one bears it out (none below the
# upper end; below the lower end, as many as below zero), and nothing
# otherwise, as the status's rule has it for a count that is not
# certified.
function _ruleStatus(found::Int, point, working::Quadratic,
                     method::DirectSolve; wall = nothing,
                     held::Union{Nothing, _HeldFactor} = nothing
                     )::Tuple{Union{Nothing, Int}, Symbol}
    window = real(eltype(working))(method.singularTolerance) *
             _statusScale(point, working)
    function countAt(σ::Real)::Union{Nothing, Int}
        at = Base.inferencebarrier(_mergedPoint)(
            _shiftedBy(working, σ); held, wall,
            amplification = method.amplification, method)
        return at isa Symbol ? nothing : _pointCount(at)
    end
    found == 0 &&
        return countAt(window) == 0 ? (0, :converged) : (nothing, :singular)
    below = countAt(-window)
    (below === nothing || below == 0) && return nothing, :singular
    return below == found ? found : nothing, :notConcave
end
# (A device's quadratic with rule parts has its point on the host, with the
# quadratic as it was given: the points at the window's ends are made
# there, of that one's working quadratic.)
_ruleStatus(found::Int, point::_HostPoint, working::Quadratic,
            method::DirectSolve; wall = nothing,
            held::Union{Nothing, _HeldFactor} = nothing
            )::Tuple{Union{Nothing, Int}, Symbol} =
    _ruleStatus(found, point.point, _workingQuadratic(point.quadratic),
                method; wall = wall === nothing ? nothing : _onHost(wall),
                held)

# Whether certified counts hold an eigenvalue within the window: none
# below its lower end and some below its upper one, each certain (the count
# at zero serves for either where it is certain: counts grow with the
# shift).
_windowHeld(at, window::Real)::Bool =
    (_noneBelow(at(0)) || _noneBelow(at(-window))) &&
    (_someBelow(at(0)) || _someBelow(at(window)))

# A point's counter with the tally of the counts that it took again in the
# wide type (`_Count.reformed`, as the bordered systems' counts carry
# theirs).
function _tallied(counted)::Tuple{Function, Base.RefValue{Int}}
    taken = Ref(0)
    function tallying(σ::Real)::_Count
        count = counted(σ)
        taken[] += count.reformed
        return count
    end
    return tallying, taken
end
_countsCheaply(point)::Bool = false
_countsCheaply(::_DensePoint)::Bool = true
_countsCheaply(point::_HostPoint)::Bool = _countsCheaply(point.point)

# Whether a point is of a quadratic with rule parts, or has one in it.
_holdsRules(point)::Bool = false
_holdsRules(::_RulePoint)::Bool = true
_holdsRules(point::_HostPoint)::Bool = _holdsRules(point.point)
_holdsRules(point::_SpanPoint)::Bool = _holdsRules(point.inner)
_holdsRules(point::_SplitPoint)::Bool =
    any(part -> _holdsRules(part.point), point.parts)

# The scale d_max of a status's window, as the direct methods take it: the
# pointwise part's norm (the largest entry of a diagonal alone), and the
# factored part's where there is none.
function _windowScale(q::Quadratic{T})::real(T) where {T}
    pointwise = _pointwiseNorm(q)
    return real(T)(pointwise > 0 ? pointwise : normBound(q))
end

# That scale at a point with rule parts, as the bordered systems take it
# there: the larger of the pointwise part's norm and the rules', which the
# package's setup of the quadratic without its factor groups has, and a
# rule point keeps; of a quadratic in parts, the parts' largest.
_statusScale(point::_RulePoint, q::Quadratic)::Real =
    point.package.systems.dMax
_statusScale(point::_SpanPoint, q::Quadratic)::Real =
    _statusScale(point.inner, point.held)
_statusScale(point::_HostPoint, q::Quadratic)::Real =
    _statusScale(point.point, point.quadratic)
_statusScale(point::_SplitPoint, q::Quadratic)::Real =
    maximum(_statusScale(part.point, part.quadratic) for part in point.parts)
_statusScale(point, q::Quadratic)::Real = _windowScale(q)

# The quadratic of A − σ for a working quadratic q, to count below σ: its
# diagonal less σ and its other parts as they are, the structures shared
# (as `_explicitPart` shares them). The centres of a diagonal in parts are
# left out: they go with the right-hand side, which a count does not read.
function _shiftedBy(q::Quadratic{T}, σ::Real)::Quadratic{T} where {T}
    d = _rowsDiagonal(q) .- real(T)(σ)
    return Quadratic{T}(q, q.c, q.b, Diagonal(d), q.lowRank, q.couplings,
                        nothing, q.rules)
end

# A bound of ‖A‖ at a point, the scale of a solution's residual: that of
# the quadratic as stored, whose errors a result's residual is taken of
# (`_solutionCertificates`), by normBound's two terms, the pointwise
# part's bound and the factored part's ‖U|C|Uᴴ‖ (`_factoredScale`). A
# point in factored form has the Gram matrix of the stored columns
# already, the one that their basis was made of (`_storedScale`), so that
# nothing is formed over the rows; a wall's span leaves it to its held
# quadratic's point (the span's columns are equalities there, of no
# core); a quadratic in parts has its parts' largest; and any other point
# the package's bound (`normBound`), which forms the columns' Gram matrix.
# (The norm of the form on the basis, U′WU′ᴴ, is not it: where the basis
# folds columns whose terms cancel, the errors are those of the stored
# terms, far above that form's norm.)
_pointNormBound(point::_FactoredPoint, q::Quadratic)::Real =
    _pointwiseNorm(q) + _storedScale(point.form, real(eltype(q)))
_pointNormBound(point::_SpanPoint, q::Quadratic)::Real =
    _pointNormBound(point.inner, q)
_pointNormBound(point::_SplitPoint, q::Quadratic)::Real =
    maximum(_pointNormBound(part.point, part.quadratic)
            for part in point.parts)
_pointNormBound(point::_HostPoint, q::Quadratic)::Real =
    _pointNormBound(point.point, point.quadratic)
_pointNormBound(point, q::Quadratic)::Real = normBound(q)

# ‖U|C|Uᴴ‖ of the groups that a form on the basis was made of, as stored
# (`_factoredScale`: normBound's factored term), from the Gram matrix of
# their columns that the form keeps, the equalities' after them; of sets
# that share no row, the largest.
function _storedScale(form::NamedTuple, ::Type{RealT})::RealT where {RealT}
    haskey(form, :sets) &&
        return maximum(set -> _storedScale(set.form, RealT), form.sets)
    r = size(form.C, 1)
    r == 0 && return zero(RealT)
    return RealT(_factoredScale([(; U = form.stored, C = form.C)],
                                form.gram[1:r, 1:r]))
end

# -----------------------------------------------------------------------------
# What a merged setup answers (src/solve/setups.jl)
# -----------------------------------------------------------------------------

_setupNormA(setup::_MergedSetup)::Real = setup.normA
_setupMethod(setup::_MergedSetup)::DirectSolve = setup.method
_setupInexact(setup::_MergedSetup)::Bool = _isInexact(setup.point)
_isResolved(setup::_MergedSetup)::Bool = true
_setupReformations(setup::_MergedSetup)::Int = setup.reformations
# (With couplings, the backward error of the pointwise part's
# factorization, in whose basis the point is made; with rule parts, what
# the package's setup of the quadratic without its factor groups says of
# its own, `of` the two verbs: the rule's solves among them, so that a rule
# block whose iterations were starved shows in it.)
_setupFactorizationError(setup::_MergedSetup)::Float64 =
    _pointwiseError(setup.point, _setupFactorizationError)
_setupZeroShiftError(setup::_MergedSetup)::Float64 =
    _pointwiseError(setup.point, _setupZeroShiftError)
_pointwiseError(point::_FactoredPoint, of::Function)::Float64 =
    point.pointwise === nothing ? 0.0 :
    Float64(point.pointwise.factor.backwardError)
_pointwiseError(point::_RulePoint, of::Function)::Float64 =
    of(point.package)
_pointwiseError(point::_HostPoint, of::Function)::Float64 =
    _pointwiseError(point.point, of)
_pointwiseError(point::_SplitPoint, of::Function)::Float64 =
    maximum(_pointwiseError(part.point, of) for part in point.parts)
_pointwiseError(point::_SpanPoint, of::Function)::Float64 =
    _pointwiseError(point.inner, of)
_pointwiseError(point, of::Function)::Float64 = 0.0
# (The rank of the factor groups' columns, the equalities' among them and
# a wall's span's beside them, as the bordered systems' compressed core
# has it where the cores are of full rank: the columns of the point's
# factor, which the basis left independent, a span's being its held
# quadratic's equalities; of a quadratic in parts the parts' sum, a span's
# columns then in every part that they enter; and of the dense solve,
# which has no factor, the numerical rank of the stored columns' Gram
# matrix, `gramRange`.)
_setupCoreRank(setup::_MergedSetup)::Int = setup.coreRank
_factorColumns(point::Union{_FactoredPoint, _RulePoint}, q::Quadratic)::Int =
    size(point.setup.QE, 2)
_factorColumns(point::_SpanPoint, q::Quadratic)::Int =
    _factorColumns(point.inner, point.held)
_factorColumns(point::_SplitPoint, q::Quadratic)::Int =
    sum(part -> _factorColumns(part.point, part.quadratic), point.parts)
_factorColumns(point::_HostPoint, q::Quadratic)::Int =
    _factorColumns(point.point, point.quadratic)
function _factorColumns(point::_DensePoint, q::Quadratic{T})::Int where {T}
    q = _workingQuadratic(q)
    _rank(q.lowRank) == 0 && return 0
    return size(last(gramRange(_stackedGram(q.layout, q.lowRank);
                               tolerance = _dependenceThreshold(real(T)))),
                2)
end
# (`_setupCheckStart`: src/solve/merged/check.jl.)
_setupSpan(setup::_MergedSetup)::Union{Nothing, AbstractMatrix} = setup.span
_sameSpan(setup::_MergedSetup, wall)::Bool =
    setup.span === nothing ? wall === nothing :
    wall !== nothing && size(setup.span) == size(wall) &&
    isequal(setup.span, wall)
