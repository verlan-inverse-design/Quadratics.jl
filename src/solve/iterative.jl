# The iterative methods (developer notes §7): conjugate gradients, with
# their deflation and preconditioners, and preconditioned Lanczos with
# its congruence and confirming runs. The split certificate is in
# src/splitCertificate.jl.

# =============================================================================
# Conjugate gradients
# =============================================================================

# (A block plan is the direct methods', which conjugate gradients take only
# for ‖A‖, normBound's factored term by its chunks, `_cgSetup`. A quadratic
# held to equalities is solved through its restricted quadratic,
# src/solve/restricted.jl, which comes back here as `held` with that
# quadratic for q where the method holds its preconditioner to the
# equalities' directions. With the wall's span, `wall`, checked: the span
# eliminated and its complement solved by products, src/solve/wall.jl.
# `kept`: what a caller keeps of these solves' set-up from one call to the
# next, `_CGKept`, made for this method, or nothing; "The set-up kept",
# below. `given`: the quadratic whose solved form q is.)
function _solve!(method::ConjugateGradient, q::Quadratic, X, W,
                 workspace::Workspace; deflation = nothing,
                 plan = nothing,
                 held::Union{Nothing, _Restricted} = nothing,
                 wall = nothing,
                 kept::Union{Nothing, _CGKept} = nothing,
                 given::Quadratic = q)::SolveResult
    wall === nothing ||
        return _wallSolve!(X, _wallSetup(method, q, wall, workspace, plan;
                                         deflation),
                           q, W, workspace; countSetup = true, given)
    _hasEqualities(q) &&
        return _heldSolve!(method, q, X, W, workspace; deflation, kept, given)
    # The stiff columns are held as equalities (`_stiffHeld`).
    stiff, made = held === nothing ? _keptStiff!(kept, method, q, plan) :
                                     (nothing, false)
    stiff === nothing ||
        return _stiffHeldSolve!(X, stiff, method, q, W, workspace;
                                deflation, countSetup = made,
                                kept = _innerKept!(kept), given)
    return _cgSolve!(X, _keptCGSetup!(kept, method, q, workspace; deflation,
                                      plan, held),
                     method, q, W, workspace)
end

# The two solves of solve!(x, Y, q, W) share the preconditioner (and its
# factorization, with couplings) and the deflation space, and run one after
# the other.
function _solveBoth!(method::ConjugateGradient, q::Quadratic, x, Y, W,
                     workspace::Workspace; deflation = nothing, plan = nothing,
                     held::Union{Nothing, _Restricted} = nothing,
                     wall = nothing,
                     kept::Union{Nothing, _CGKept} = nothing,
                     given::Quadratic = q
                     )::Tuple{SolveResult, SolveResult}
    if wall !== nothing
        # One setup with the span for both (src/solve/wall.jl).
        setup = _wallSetup(method, q, wall, workspace, plan; deflation)
        return _wallSolve!(x, setup, q, nothing, workspace;
                           countSetup = true, given),
               _wallSolve!(Y, setup, q, W, workspace; given)
    end
    _hasEqualities(q) &&
        return _heldSolveBoth!(method, q, x, Y, W, workspace; deflation,
                               kept, given)
    stiff, made = held === nothing ? _keptStiff!(kept, method, q, plan) :
                                     (nothing, false)
    if stiff !== nothing
        inner = _innerKept!(kept)
        return _stiffHeldSolve!(x, stiff, method, q, nothing, workspace;
                                deflation, countSetup = made, kept = inner,
                                given),
               _stiffHeldSolve!(Y, stiff, method, q, W, workspace; deflation,
                                kept = inner, given)
    end
    setup = _keptCGSetup!(kept, method, q, workspace; deflation, plan, held)
    return _cgSolve!(x, setup, method, q, nothing, workspace),
           _cgSolve!(Y, setup, method, q, W, workspace)
end

# -----------------------------------------------------------------------------
# The set-up kept
# -----------------------------------------------------------------------------
#
# What conjugate gradients' solves of one quadratic share is made by the
# first of them and kept where a caller keeps it (`_CGKept`): the stiff
# columns' structure, the restricted quadratic of a quadratic held to
# equalities, and the iteration's set-up, which each call made again (the
# coarse system of the stiff columns, and with `preconditionerColumns` a
# direct setup of the thinned quadratic, at every solve of a caller's
# right-hand sides). The directions a caller deflates enter the iteration's
# set-up through their space alone, which other directions replace
# (`_keptCGSetup!`): a dual program's change from one point to the next,
# and the preconditioner stays. The solutions are those of a call that
# makes its own, bit for bit; a result counts the products of the parts
# its call made, the deflation space's among them.

# A new `_CGKept` for the solves of one quadratic by `method`, its set-up
# to be made in a workspace of its own within `storage`; `gram`, the Gram
# matrix of the quadratic's factor groups where the caller holds it.
_cgKept(method::ConjugateGradient, storage::Workspace,
        gram::Union{Nothing, _KeptGram} = nothing)::_CGKept =
    _CGKept(_subWorkspace(storage, :cgKept), method, gram, false, nothing,
            nothing, nothing, nothing, nothing)

# Whether a kept set-up serves a solve by `method`: what the set-up reads
# of the method is the same (the tolerance and the iterations' limit are
# the iteration's alone).
function _servesCG(kept::_CGKept, method::ConjugateGradient)::Bool
    a = kept.method
    return a.preconditioner === method.preconditioner &&
           a.pointwise == method.pointwise &&
           a.stiffness == method.stiffness &&
           a.coreTolerance == method.coreTolerance &&
           a.preconditionerColumns === method.preconditionerColumns &&
           a.curvatureTolerance == method.curvatureTolerance
end
_servesCG(kept, method)::Bool = false
_sameDirections(a, b)::Bool =
    a === nothing ? b === nothing :
    b !== nothing && size(a) == size(b) && isequal(a, b)

# The stiff columns' structure of q (`_stiffHeld`) and whether this call
# made it, whose products are then the call's to count: from `kept` where a
# caller keeps the set-up, made at the first call.
function _keptStiff!(kept::Union{Nothing, _CGKept},
                     method::ConjugateGradient, q::Quadratic,
                     plan)::Tuple{Any, Bool}
    kept === nothing && return _stiffHeld(method, q, plan), true
    kept.asked && return kept.stiff, false
    kept.stiff = _stiffHeld(method, q, plan; kept.gram)
    kept.asked = true
    return kept.stiff, true
end

# The iteration's set-up of q (`_cgSetup`): from `kept` where a caller
# keeps it, made at the first call, in the kept set-up's own storage. For
# other directions to deflate than those it was made with, the same set-up
# with their space in the place of the old one, which is what a set-up made
# anew holds: nothing else of it reads the directions.
function _keptCGSetup!(kept::Union{Nothing, _CGKept},
                       method::ConjugateGradient, q::Quadratic,
                       workspace::Workspace; deflation = nothing,
                       options...)::_CGSetup
    kept === nothing &&
        return _cgSetup(method, q, workspace; deflation, options...)
    if kept.setup === nothing
        kept.setup = _cgSetup(method, q, kept.workspace; deflation,
                              kept.gram, options...)
    elseif _sameDirections(kept.deflation, deflation)
        # (Its space's products are the call's that made it.)
        (; normA, factor, Minv, rules, held, columns) = kept.setup
        return _CGSetup(normA, factor, Minv, rules, kept.setup.deflation, 0,
                        held, columns)
    else
        (; normA, factor, Minv, rules, held, columns) = kept.setup
        space, products = _deflationSpace(method, q, normA, deflation)
        kept.setup = _CGSetup(normA, factor, Minv, rules, space, products,
                              held, columns)
    end
    kept.deflation = deflation === nothing ? nothing : copy(deflation)
    return kept.setup
end

# The restricted quadratic of q, held to equalities, where no caller holds
# it: from `kept` where a caller keeps the set-up, formed at the first
# call.
function _keptRestricted!(kept::Union{Nothing, _CGKept},
                          q::Quadratic)::_Restricted
    kept === nothing && return _restricted(q)
    kept.restricted === nothing && (kept.restricted = _restricted(q))
    return kept.restricted
end

# What `kept` keeps of the solve that a solve of its quadratic calls, on
# the restricted quadratic of one held to equalities (the stiff columns
# among them): nothing where nothing is kept.
function _innerKept!(kept::Union{Nothing, _CGKept})::Union{Nothing, _CGKept}
    kept === nothing && return nothing
    kept.inner === nothing &&
        (kept.inner = _CGKept(_subWorkspace(kept.workspace, :inner),
                              kept.method, nothing, false, nothing, nothing,
                              nothing, nothing, nothing))
    return kept.inner
end

# A kept set-up as the keyword of the solves that take one: conjugate
# gradients'.
_keptKeyword(method, kept)::NamedTuple = (;)
_keptKeyword(::ConjugateGradient, kept::_CGKept)::NamedTuple = (; kept)

# What a Lagrangian's evaluation slot reads of a kept set-up, as of a
# direct solve's (src/qcqp/evalSlots.jl): its method; no span; and nothing
# for a direct check to start from.
_setupMethod(kept::_CGKept)::SolveMethod = kept.method
_sameSpan(::_CGKept, wall)::Bool = wall === nothing
_setupSpan(::_CGKept)::Nothing = nothing
_setupCheckStart(::_CGKept, method, workspace::Workspace)::Nothing = nothing

# What the right-hand sides share (`_CGSetup`): ‖A‖, the preconditioner,
# with couplings T⁻ᴴ|D_T|⁻¹T⁻¹ from the factorization at 0, and the deflation
# space of a caller's directions (`deflation`), or nothing (stiff columns
# are held, not deflated). ‖A‖ is normBound(q), by `plan` where a caller
# holds q's (an evaluation slot's), which spares planning q again, and
# from `gram` where it holds the factor groups' Gram matrix. With
# `held`, q is the restricted quadratic of one held to equalities, and the
# preconditioner, where there is one, is held to their directions
# (`_heldPreconditioner`, src/solve/restricted.jl); where it cannot be, the
# iteration runs without one, and the setup says so (`held = :refused`).
# Where the method keeps columns of the factored part in its
# preconditioner (`preconditionerColumns`), that preconditioner is made for
# the quadratic without its equalities and taken where its count allows
# (`_withColumns`); otherwise, and where it is refused, the pointwise
# part's serves as it would without the option.
function _cgSetup(method::ConjugateGradient, q::Quadratic{T},
                  workspace::Workspace; deflation = nothing,
                  plan::Union{Nothing, BlockPlan} = nothing,
                  held::Union{Nothing, _Restricted} = nothing,
                  gram::Union{Nothing, _KeptGram} = nothing
                  )::_CGSetup where {T}
    RealT = real(T)
    normA = _cgNorm(q, plan, gram)
    # |D| (with couplings, from the factorization at 0) for :diagonal, and
    # for :auto where the pointwise part is positive definite, the case it
    # is made for (`_positivePointwise`); none for :none, and for :auto
    # where the part is not (developer notes §7, "The preconditioner").
    preconditioned = method.preconditioner !== :none
    factor = (preconditioned && q.pointwise !== nothing) ?
             _factorPointwise(q, zero(RealT), method.pointwise; workspace) :
             nothing
    if method.preconditioner === :auto && !_positivePointwise(q, factor)
        factor, Minv = nothing, nothing
    else
        Minv = _diagonalPreconditioner(q, method.preconditioner, normA,
                                       factor)
    end
    # With rule parts, the rule rows take each rule's preconditioner.
    rules = preconditioned && q.rules !== nothing ?
            _rulePreconditioners(q) : nothing
    space, setupProducts = _deflationSpace(method, q, normA, deflation)
    # (`asked`: columns asked for; where they are not taken the setup says
    # so, `:refused`, for the solve's details.)
    asked = method.preconditionerColumns !== :none
    bare = _CGSetup(normA, factor, Minv, rules, space, setupProducts,
                    nothing, asked ? :refused : nothing)
    if asked
        # (M is made for the quadratic without its equalities, with that
        # quadratic's bound on ‖A‖.)
        source, bound = held === nothing ? (q, normA) :
                                           (held.source, held.normA)
        kept = _columnsPreconditioner(method, source, workspace, bound)
        with = kept === nothing ? nothing :
               _withColumns(method, bare, kept, q, held, workspace)
        with === nothing || return with
    end
    (held === nothing || (Minv === nothing && rules === nothing)) &&
        return bare
    # M⁻¹ as it is, applied to the equalities' columns and never read.
    bare!(Z, E)::AbstractMatrix = _precondition!(Z, E, bare, q, workspace)
    form = _heldPreconditioner(held, bare!,
                               _preconditionedEltype(bare, held.F))
    form === nothing &&
        return _CGSetup(normA, nothing, nothing, nothing, space,
                        setupProducts, :refused, bare.columns)
    return _CGSetup(normA, factor, Minv, rules, space, setupProducts, form,
                    bare.columns)
end

# The setup `bare` with the preconditioner `kept`, which keeps columns of
# the factored part (`_columnsPreconditioner`), where it may be taken, or
# nothing: it must be positive definite where the iteration runs. Without
# equalities that is a count of no negative eigenvalue. Held to their
# directions, it is M on the directions that must be definite, which the
# equalities' Gram matrix in M⁻¹ decides from M's count
# (`_heldPreconditioner`): a pointwise part of both signs serves where the
# equalities and the kept columns take its negative directions.
function _withColumns(method::ConjugateGradient, bare::_CGSetup,
                      kept::_ColumnsPreconditioner, q::Quadratic,
                      held::Union{Nothing, _Restricted},
                      workspace::Workspace)::Union{Nothing, _CGSetup}
    (; normA, factor, Minv, rules, deflation, setupProducts) = bare
    with(form)::_CGSetup =
        _CGSetup(normA, factor, Minv, rules, deflation, setupProducts, form,
                 kept)
    held === nothing &&
        return kept.negativeCount == 0 ? with(nothing) : nothing
    bare!(Z, E)::AbstractMatrix = _preconditionColumns!(Z, E, kept)
    form = _heldPreconditioner(held, bare!, _setupEltype(kept.setup, held.F);
                               kept.negativeCount)
    return form === nothing ? nothing : with(form)
end

# The preconditioner that keeps columns of q's factored part beside its
# pointwise part P (`preconditionerColumns` of `ConjugateGradient`;
# developer notes §7, "Columns in the preconditioner"), made for q without
# its equalities: M = P + U₁Λ₁U₁ᴴ, with U₁, Λ₁ the kept columns of the
# compression of q's factor groups (§6), the equality groups aside. M is
# held as a quadratic, the thinned one, whose direct setup applies M⁻¹ by
# the bordered system of §6 (nothing divides by a small diagonal entry: the
# small set joins the border) and certifies M's count of negative
# eigenvalues. P enters as it is, signed: where the kept columns, or a held
# quadratic's equalities, take its negative directions, M is definite
# where |P| is not A's shape at all.
#
# The columns kept: `:positive`, every column of positive core value, with
# which A − M is the negative columns left out, so that M ⪰ A; `:stiff`,
# those whose share |Λᵢ|‖uᵢ‖² is at least `stiffness`·d_max, the
# deflation's test (`_stiffColumns`); or a number of them, the positive
# ones first and by share among them, then the negative ones by share (0
# keeps none: P alone, signed).
#
# Nothing where there is no such preconditioner: with `:none` for the
# pointwise part's, with rule parts, without a pointwise part, or where the
# thinned quadratic's setup does not certify M's count with no eigenvalue
# within the window of zero (`_clearOfZero`: a singular M, whose inverse
# nothing applies, or a count that the bordered system's inertia does not
# certify).
#
# The kept columns stay in their groups, each on its group's support, so
# that the thinned quadratic has q's structure less what it leaves out, and
# its setup is the direct methods' by the block plan of that structure
# (`blockPlan`): where q splits into chunks so does M, and M's set-up and
# each application of its inverse cost what a direct solve of q does. The
# groups are compressed each on its own (`_groupwiseCompressed`), which is
# all the choice of columns reads. `normA` is the caller's bound on ‖A‖,
# q's: the scale of `:stiff`'s test where q has no pointwise norm, as the
# deflation's test takes it (`_stiffColumns`), and otherwise only stored
# with the compressions.
#
# (Until 2026-12-22 the kept columns were formed on every row as one group,
# which a plan can only hold whole, a bordered system of the order of all
# of them; the groups were compressed with the Gram matrix of all their
# columns stacked and its largest eigenvalue, O(p³) for p columns; and
# `:stiff`'s scale without a pointwise norm was the kept groups' own
# factored norm, which a block plan's bound may exceed, up to twice:
# developer notes §7, "Columns in the preconditioner", has the times.)
function _columnsPreconditioner(method::ConjugateGradient, q::Quadratic{T},
                                workspace::Workspace, normA::Real
                                )::Union{Nothing,
                                         _ColumnsPreconditioner} where {T}
    (method.preconditioner !== :none && q.rules === nothing &&
     (q.D !== nothing || q.couplings !== nothing)) || return nothing
    groups = q.lowRank === nothing ? LowRank[] :
             LowRank[group for group in q.lowRank if !group.hard]
    d = q.D === nothing ? nothing : q.D.diag
    kept = _keptColumns(method, q, groups, normA)
    thinned = _withCouplingsOf(q; D = d, lowRank = isempty(kept.groups) ?
                                                   nothing : kept.groups)
    work = _subWorkspace(workspace, :preconditionerColumns)
    direct = DirectSolve(T; method.coreTolerance, method.pointwise)
    setup = _directSetup(direct, thinned, work, blockPlan(thinned))
    (setup.negativeCount isa Integer &&
     _clearOfZero(setup, direct, thinned, work)) || return nothing
    return _ColumnsPreconditioner(thinned, setup, length(kept.chosen),
                                  Int(setup.negativeCount), work)
end

# The columns at most that one call of the compression takes of the groups
# compressed each on its own (`_groupwiseCompressed`): the Gram matrix a
# call forms is of that order, where one call for every group forms it of
# the order of all their columns. The results do not depend on it.
const _COMPRESSION_BATCH = 256

# The factor groups `groups` of q, each compressed on its own as the direct
# methods compress it (`_compress`, developer notes §6), for a caller that
# reads the groups' columns and their core values and nothing between two
# groups: consecutive groups in batches of `_COMPRESSION_BATCH` columns at
# most, each batch over the pairs (g, g) alone and with the scales given,
# so that neither the Gram matrix of every group's columns stacked (p × p)
# nor its largest eigenvalue (O(p³)) is formed. A group's columns and
# values are those of the compression of all the groups at once, bit for
# bit: a group is reduced and factored from its own block of that matrix.
# Returns the groups that keep columns, each as (support, U, Λ): its
# columns on the rows of its support, on the groups' device, and their
# core values on the host.
function _groupwiseCompressed(q::Quadratic{T}, groups::AbstractVector,
                              coreTolerance::Real,
                              normA::Real)::Vector{NamedTuple} where {T}
    RealT = real(T)
    pieces = NamedTuple[]
    isempty(groups) && return pieces
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    largest = _maxAbs(d)
    dMax = largest > 0 ? largest : RealT(normA)
    prototype = _zerosLike(first(groups).U, T, q.n, 0)
    start = 1
    while start <= length(groups)
        stop, columns = start, size(groups[start].U, 2)
        while stop < length(groups) &&
              columns + size(groups[stop + 1].U, 2) <= _COMPRESSION_BATCH
            stop += 1
            columns += size(groups[stop].U, 2)
        end
        batch = groups[start:stop]
        compressed = _compress(q.layout, d, batch, largest, coreTolerance,
                               prototype; normA = RealT(normA), dMax,
                               bracket = false,
                               pairs = [(g, g) for g in eachindex(batch)])
        for group in compressed.groups
            push!(pieces, (; group.support, group.U,
                           Λ = compressed.Λhost[group.columns]))
        end
        start = stop + 1
    end
    return pieces
end

# The columns of q's factor groups `groups` that the preconditioner keeps
# (`_columnsPreconditioner`): `groups`, the factor groups of the thinned
# quadratic, each the kept columns of one group's compression on that
# group's support with their core values; `chosen`, the kept columns'
# positions in the compressions' core values stacked; and those values,
# `core`.
function _keptColumns(method::ConjugateGradient, q::Quadratic{T},
                      groups::AbstractVector,
                      normA::Real)::NamedTuple where {T}
    RealT = real(T)
    pieces = _groupwiseCompressed(q, groups, method.coreTolerance, normA)
    ends = cumsum(Int[length(piece.Λ) for piece in pieces])
    ranges = [stop-length(piece.Λ)+1:stop
              for (piece, stop) in zip(pieces, ends)]
    Λ = reduce(vcat, [piece.Λ for piece in pieces]; init = RealT[])
    chosen = _preconditionerColumns(method, Λ, pieces, ranges, q, normA)
    kept = LowRank[]
    for (piece, range) in zip(pieces, ranges)
        lo = searchsortedfirst(chosen, first(range))
        hi = searchsortedlast(chosen, last(range))
        mine = chosen[lo:hi] .- (first(range) - 1)
        isempty(mine) && continue
        U = length(mine) == length(range) ? piece.U : piece.U[:, mine]
        push!(kept, LowRank(U, _onDeviceOf(U, Matrix(Diagonal(
            piece.Λ[mine]))); support = piece.support))
    end
    return (; groups = kept, chosen, core = Λ)
end

# Whether a direct setup certifies that its quadratic M has no eigenvalue
# within the window of zero (window = singularTolerance·d_max, the direct
# solve's), so that M⁻¹ exists and M's count of negative eigenvalues is
# that of every matrix within the window of it. Without negative
# eigenvalues the status says so (:converged: none below +window). With
# some, :notConcave says only that one lies below −window, as a solve
# needs, and another may lie at zero: the counts below −window and
# +window must both be the count at zero. `q` is M, and `workspace` the
# setup's.
function _clearOfZero(setup::_DirectSetup, method::DirectSolve,
                      q::Quadratic, workspace::Workspace)::Bool
    window = oftype(setup.compressed.dMax, method.singularTolerance) *
             setup.compressed.dMax
    window > 0 || return false                       # M = 0
    setup.status === :converged && return true
    setup.status === :notConcave || return false
    below = _certainValue(_countBelow(setup.systems, -window))
    above = _certainValue(_countBelow(setup.systems, window))
    return below !== nothing && below == above == setup.negativeCount
end

# The same of a setup by a block plan's chunks, whose window is the whole
# quadratic's on every chunk. Without a border M is its chunks side by
# side, and clear of zero where each of them is (the composed status hides
# a chunk singular at zero beside one with a negative eigenvalue). With a
# border the two counts are the composition's (`_composedCount`), as the
# setup's own status takes them.
function _clearOfZero(setup::_ChunkedSetup, method::DirectSolve,
                      q::Quadratic, workspace::Workspace)::Bool
    window = oftype(setup.scales.dMax, method.singularTolerance) *
             setup.scales.dMax
    window > 0 || return false                       # M = 0
    setup.status === :converged && return true
    setup.status === :notConcave || return false
    setup.border === nothing &&
        return all(c -> _clearOfZero(setup.setups[c], method,
                                     setup.quadratics[c],
                                     setup.workspaces[c]),
                   eachindex(setup.setups))
    count(σ)::Union{Nothing, Int} = _certainValue(_composedCount(
        setup.border, setup.quadratics, setup.plan, method, setup.scales, σ,
        c -> setup.setups[c].systems,
        _subWorkspace(workspace, :clearOfZero), q))
    below, above = count(-window), count(window)
    return below !== nothing && below == above == setup.negativeCount
end

# The columns of the groups' compressions that the preconditioner keeps
# (`_columnsPreconditioner`), by the method's rule, as sorted positions in
# the core values stacked, Λ: those of `pieces[g]` (`_groupwiseCompressed`)
# at `ranges[g]`.
function _preconditionerColumns(method::ConjugateGradient, Λ::Vector,
                                pieces::AbstractVector,
                                ranges::AbstractVector, q::Quadratic{T},
                                normA::Real)::Vector{Int} where {T}
    RealT = real(T)
    rule = method.preconditionerColumns
    rule === :positive && return findall(>(0), Λ)
    weights = zeros(RealT, length(Λ))
    for (piece, range) in zip(pieces, ranges)
        weights[range] .= abs.(piece.Λ) .* _columnNorms(piece.U) .^ 2
    end
    if rule === :stiff
        pointwiseNorm = _pointwiseNorm(q)
        dScale = pointwiseNorm > 0 ? pointwiseNorm : RealT(normA)
        return findall(>=(RealT(method.stiffness) * dScale), weights)
    end
    # A number of columns: the positive ones first, by share among them.
    order = sort(eachindex(Λ); by = i -> (Λ[i] <= 0, -weights[i]))
    return sort(order[1:min(rule, length(order))])
end

# ‖A‖'s bound for conjugate gradients: normBound(q), by `plan` where a
# caller holds q's (its factored term by the plan's chunks; a mixed
# quadratic's plan is its realification's business). From `gram`, the
# caller's Gram matrix of q's factor groups with that term (`_keptGram!`,
# held only where q is kept whole and has no couplings), the same value
# bit for bit.
function _cgNorm(q::Quadratic{T}, plan::Union{Nothing, BlockPlan},
                 gram::Union{Nothing, _KeptGram} = nothing
                 )::Real where {T}
    gram === nothing ||
        return real(T)(_pointwiseNorm(q) + real(T)(_factoredTerm!(gram)))
    return isMixed(q) || plan === nothing ? normBound(q) :
           _normBound(q, _pointwiseNorm(q); plan = _planOf(q, plan))
end

# Whether the pointwise part is positive definite, where |D| is the
# preconditioner of A = D + (rank r) that converges in r + 1 steps: every
# diagonal entry positive, or with couplings every pivot of its
# factorization at 0. Without a diagonal it is not.
_positivePointwise(q::Quadratic, factor)::Bool =
    factor !== nothing ? all(d -> real(d) > 0, factor.d) :
    q.D !== nothing && all(d -> real(d) > 0, q.D.diag)

# Conjugate gradients without a deflation space: the iteration on the
# block of active columns (`_cgIteration!`), every column stopping at its
# own tolerance and only the active ones multiplied (developer notes §7),
# with the certificates of `_cgResult`.
function _cgSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                   method::ConjugateGradient, q::Quadratic{T}, W,
                   workspace::Workspace)::SolveResult where {T}
    setup.deflation === nothing ||
        return _deflatedCGSolve!(Xout, setup, method, q, W, workspace)
    Wmatrix = _columns(q, W)
    rhs = W === nothing ?
          _asMatrix(_stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)) :
          Wmatrix
    rhsNorms = _columnNorms(rhs)
    _finiteRightHandSide(rhsNorms, rhs) ||
        return _nonFiniteSolve(Xout, setup.factor)
    # X, the caller's array, is the result; the rest is workspace storage.
    X = _asMatrix(Xout)
    run = _cgIteration!(X, setup, method, q, rhs, workspace)
    # Certificates from the true errors, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, setup.normA, rhsNorms, run.status,
                     run.iterations, setup.setupProducts + run.products,
                     run.direction, setup.factor, workspace,
                     _cgDetails(setup))
end

# Conjugate gradients on A Z = G from Z = 0, column by column. A column
# stops when its recurrence residual reaches method.tolerance relative to
# its right-hand side (or is not a number), and every column where rᴴM⁻¹r
# vanishes; a curvature pᴴAp ≤ curvatureTolerance·‖A‖·‖p‖² stops the
# iteration (`_curvatureStop`).
#
# Only the active columns are multiplied and preconditioned (a last one
# beside a stale one). They form a block, the first a columns of the
# workspace's arrays (E, W, P and AP), and a column that stops leaves it for
# good, the block's last column taking its place (`_leaveBlock!`; developer
# notes §10, "Only the active columns are multiplied"). Z, the caller's
# array, holds each column's iterate in its own place. Returns the status,
# the iterations and products, and the unit direction of a negative
# curvature (of the first such column of G) or nothing.
function _cgIteration!(Z::AbstractMatrix, setup::_CGSetup,
                       method::ConjugateGradient, q::Quadratic{T},
                       G::AbstractMatrix,
                       workspace::Workspace)::NamedTuple where {T}
    RealT = real(T)
    c = size(G, 2)
    TZ = _preconditionedEltype(setup, G)
    fill!(Z, 0)
    E = copyto!(_scratch(workspace, :recurrenceErrors, G, eltype(G),
                         size(G)...), G)
    W = _precondition!(_scratch(workspace, :preconditioned, G, TZ, size(G)...),
                       E, setup, q, workspace)
    P = copyto!(_scratch(workspace, :directions, G, TZ, size(G)...), W)
    AP = _scratch(workspace, :directionProducts, G, TZ, size(G)...)
    # Each column's state, by its index j.
    ez = real.(_columnDots(E, W))                # rᴴM⁻¹r
    rhsNorms = _columnNorms(G)
    # The block: column order[p] at position p ≤ a, without the columns that
    # have nothing to solve.
    order = collect(1:c)
    idle = findall(j -> !(rhsNorms[j] > 0 && ez[j] > 0), 1:c)
    # A column with a right-hand side whose rᴴM⁻¹r is not positive has
    # nothing that the preconditioner resolves (M⁻¹r lost to its rounding,
    # or an M that is not positive definite on it): it stays as it is, and
    # the solve is not converged whatever the other columns do.
    unresolved = any(j -> rhsNorms[j] > 0 && !(ez[j] > 0), 1:c)
    a = _leaveBlock!(order, c, idle, E, P)
    Zblock = _blockColumns(Z, order, a)
    status = a > 0 ? :maxIterations : :converged
    direction = nothing
    iterations = products = 0
    flat = RealT(method.curvatureTolerance * setup.normA)
    while a > 0 && iterations < method.maxIterations
        iterations += 1
        columns = order[1:a]
        Pb, APb = view(P, :, 1:a), view(AP, :, 1:a)
        Eb, Wb = view(E, :, 1:a), view(W, :, 1:a)
        # A single column is multiplied beside a stale one: faer takes one
        # column through its matrix–vector kernel, which rounds differently
        # from its products of several, and the iterates would leave the
        # path they follow in a block (developer notes §10).
        width = a == 1 && c > 1 ? 2 : a
        applyA!(view(AP, :, 1:width), q, view(P, :, 1:width))
        products += width
        curvature = real.(_columnDots(Pb, APb))
        # Without a tolerance (flat = 0) the test is the sign alone, and
        # the lengths cost a reduction and a transfer for nothing.
        lengths² = iszero(flat) ? nothing : _columnNorms(Pb) .^ 2
        breakdown = iszero(flat) ? any(curvature .<= 0) :
                    any(curvature .<= flat .* lengths²)
        if breakdown
            # A negative curvature proves A indefinite, one within rounding
            # of zero proves nothing (`_curvatureStop`).
            stopLengths² = something(lengths², _columnNorms(Pb) .^ 2)
            status, direction = _curvatureStop(curvature, stopLengths²,
                                               trues(a), Pb, flat;
                                               rank = columns)
            break
        end
        α = ez[columns] ./ curvature
        stepLength = _deviceRow(Z, α)
        Zblock .+= Pb .* stepLength
        Eb .-= APb .* stepLength
        # As the product: a rule's preconditioner may round one column
        # apart from several.
        _precondition!(view(W, :, 1:width), view(E, :, 1:width), setup, q,
                       workspace; capacity = c)
        ezNext = real.(_columnDots(Eb, Wb))
        residualNorms = _columnNorms(Eb)
        # A column whose rᴴM⁻¹r came to zero stops below; it is resolved
        # only where its residual is at its tolerance.
        if any(iszero, ezNext)
            unresolved |= any(p -> iszero(ezNext[p]) &&
                                   residualNorms[p] > method.tolerance *
                                                      rhsNorms[columns[p]],
                              1:a)
        end
        # The positions of the columns that have met their tolerance.
        stops = Int[]
        for (p, j) in enumerate(columns)
            done = iszero(ezNext[p]) ||
                   !(residualNorms[p] > method.tolerance * rhsNorms[j])
            done && push!(stops, p)
        end
        if length(stops) == a
            status = :converged
            break
        end
        Pb .= Wb .+ Pb .* _deviceRow(Z, ezNext ./ ez[columns])
        ez[columns] .= ezNext
        if !isempty(stops)
            a = _leaveBlock!(order, a, stops, E, P)
            Zblock = _blockColumns(Z, order, a)
        end
    end
    status === :converged && unresolved && (status = :unresolvedCurvature)
    return (; status, iterations, products, direction)
end

# The block of `_cgIteration!` without the positions `stops` (ascending)
# among its first a: from the last of them down, each takes the column at
# the block's last position, with its error and direction (its own are no
# longer read; W and AP are recomputed before they are), and the block
# shrinks by one. Returns the new a.
function _leaveBlock!(order::Vector{Int}, a::Integer,
                      stops::AbstractVector{<:Integer}, E::AbstractMatrix,
                      P::AbstractMatrix)::Int
    for p in Iterators.reverse(stops)
        if p < a
            view(E, :, p) .= view(E, :, a)
            view(P, :, p) .= view(P, :, a)
            order[p], order[a] = order[a], order[p]
        end
        a -= 1
    end
    return a
end

# The columns of Z in the block of `_cgIteration!`, in its order: a strided
# view while they are contiguous, through device indices otherwise.
_blockColumns(Z::AbstractMatrix, order::Vector{Int}, a::Integer
              )::AbstractMatrix =
    view(Z, :, _indexSet(Z, view(order, 1:a)))

# The result of a conjugate-gradient solve (`_cgSolve!`,
# `_deflatedCGSolve!`) with its certificates from the true errors of X,
# not the recurrence's, which cost a product per column; a converged
# solution that is not finite (an overflow on the way) solves nothing.
function _cgResult(Xout::AbstractVecOrMat, X::AbstractMatrix,
                   q::Quadratic, Wmatrix, normA::Real, rhsNorms,
                   status::Symbol, iterations::Integer, products::Integer,
                   direction, factor, workspace::Workspace,
                   details::NamedTuple = (;))::SolveResult
    errors = _trueErrors(q, X, Wmatrix, nothing, workspace)
    residuals = _residuals(errors, X, normA, rhsNorms)
    products += size(X, 2)
    status === :converged && any(!isfinite, residuals) && (status = :singular)
    return SolveResult(Xout, status, Float64(maximum(residuals)), iterations,
                       products, direction, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing, 0.0, 0, details)
end

# What a conjugate-gradient solve reports beside its fields (`details` of
# its result): that its preconditioner could not be held to the directions
# of a quadratic's equalities (`preconditioner = :refused`), and it ran
# without one; where the method asks for columns of the factored part in
# it, how many it keeps with its count of negative eigenvalues, or
# `:refused` where it was not taken; nothing otherwise.
_cgDetails(setup::_CGSetup)::NamedTuple =
    merge(setup.held === :refused ? (; preconditioner = :refused) : (;),
          _columnsDetails(setup.columns))
_columnsDetails(::Nothing)::NamedTuple = (;)
_columnsDetails(columns::Symbol)::NamedTuple =
    (; preconditionerColumns = columns)
_columnsDetails(columns::_ColumnsPreconditioner)::NamedTuple =
    (; preconditionerColumns = (; columns.kept, columns.negativeCount))

# Whether a right-hand side is finite, from its columns' norms: where a norm
# is not, the entries decide (a finite right-hand side whose squares overflow
# goes on, and the iteration's own tests then find nothing resolved).
_finiteRightHandSide(rhsNorms, rhs::AbstractVecOrMat)::Bool =
    all(isfinite, rhsNorms) || all(isfinite, rhs)

# Conjugate gradients on a right-hand side that is not finite: there is
# nothing to solve, and a column the iteration never enters (its norm
# compares false with everything) must not come back as a converged zero.
# The solution is NaN and the status `:singular`, as for the direct solve's
# breakdown.
function _nonFiniteSolve(Xout::AbstractVecOrMat, factor)::SolveResult
    fill!(Xout, NaN)
    return SolveResult(Xout, :singular, Inf, 0, 0, nothing, nothing,
                       factor === nothing ? 0.0 : factor.backwardError,
                       nothing, 0.0)
end

# A deflated solve whose caller's directions hold one of negative curvature
# (`_deflationSpace`): A is not positive definite, and the solve ends before
# the iteration, as at the iteration's own test, with that direction and the
# solution zero, whose residual is the right-hand side's.
function _negativeCurvatureSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                                  q::Quadratic, Wmatrix, products::Integer,
                                  workspace::Workspace)::SolveResult
    X = fill!(_asMatrix(Xout), 0)
    errors = _trueErrors(q, X, Wmatrix, nothing, workspace)
    rhsNorms = _columnNorms(errors)          # the errors of 0: rhs itself
    residuals = _residuals(errors, X, setup.normA, rhsNorms)
    return SolveResult(Xout, :negativeCurvature,
                       Float64(maximum(residuals; init = 0.0)), 0,
                       products + size(X, 2), setup.deflation.negative,
                       nothing,
                       setup.factor === nothing ? 0.0 :
                                                  setup.factor.backwardError,
                       nothing, 0.0)
end

# Conjugate gradients deflated by the coarse basis Z of `_deflationSpace`
# (developer notes §7), the Ritz vectors of a caller's directions. After
# Saad, Yeung, Erhel and Guyomarc'h (2000): the part of the solution along
# Z comes from the coarse matrix E = ZᴴAZ, and every search direction is
# made A-orthogonal to Z, so the iteration runs on the complement. The
# recurrence's inner products are those of the preconditioned residual
# after that projection, the line search's along the direction. The
# coarse correction is applied at every step: rounding in the products AP
# leaves components of the errors along AZ, of size ε‖A‖, that the recursion
# alone never removes. The first coarse solve is refined once where the
# error it leaves is its own, and a column is done, besides at its
# tolerance, where its error is at the rounding of the coarse solve's
# subtraction, and where its direction is spent. A caller's direction of
# negative curvature ends the solve before the iteration, with that
# direction. (Stiff factored columns are not deflated: they are held as
# equalities, `_stiffHeld`, and reach no iteration.) Returns what
# `_cgSolve!` returns.
function _deflatedCGSolve!(Xout::AbstractVecOrMat, setup::_CGSetup,
                           method::ConjugateGradient, q::Quadratic{T}, W,
                           workspace::Workspace)::SolveResult where {T}
    RealT = real(T)
    (; normA, factor, deflation) = setup
    (; Z, AZ, E) = deflation
    Wmatrix = _columns(q, W)
    X = fill!(_asMatrix(Xout), 0)            # the caller's array
    products = setup.setupProducts           # AZ, formed with the setup
    deflation.negative === nothing ||
        return _negativeCurvatureSolve!(Xout, setup, q, Wmatrix, products,
                                        workspace)
    if W === nothing
        given = _stationaryRightHandSide!(
            _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q)
        rhs, rhsNorms = _asMatrix(given), [norm(given)]
    else
        rhs, rhsNorms = Wmatrix, _columnNorms(Wmatrix)
        given = Wmatrix
    end
    _finiteRightHandSide(rhsNorms, given) ||
        return _nonFiniteSolve(Xout, factor)
    m = size(rhs, 2)
    TZ = _preconditionedEltype(setup, rhs)
    # E⁻¹B on the host, and the coarse solution E⁻¹Zᴴ·R of residuals R
    # (k × m). A B that is not finite (an overflow on the way) gives NaN, so
    # that the iteration ends by its own tests rather than by an exception.
    coarseSolve(B)::Matrix = all(isfinite, B) ? solveLU(E, B) :
                             fill!(similar(B, float(eltype(B))), NaN)
    coarse(R)::Matrix = coarseSolve(Array(multiply(Z', R)))
    # The preconditioned residual V made A-orthogonal to Z, in place: V̂ = ΠV,
    # Π = I − Z E⁻¹(AZ)ᴴ (E is Hermitian: the Ritz values' diagonal), so
    # that (AZ)ᴴP = 0 after it. The recurrence's inner products are eᴴV̂, which
    # is eᴴV in exact arithmetic (Zᴴe = 0 after the coarse correction) and
    # the step that minimizes along the direction in floating point: e
    # keeps parts along Z at the products' rounding, which a
    # preconditioner that is large there (|D|⁻¹ on the near-null
    # coordinates of a wall's face, 10⁸ against 1) makes most of eᴴV, a
    # step hundreds of times too long (developer notes §7).
    project!(V)::AbstractMatrix =
        multiply!(V, Z,
                  _onDeviceOf(Z, coarseSolve(Array(multiply(AZ', V)))),
                  -1, true)
    # Where the coarse solve has left nothing outside Z, V and its part
    # along Z cancel to rounding, a direction that is no direction (its
    # step would be the residual's rounding divided by its own): the
    # column is spent. So is one whose eᴴV̂ is not positive: what is left
    # of its error lies along Z, to rounding.
    spent(P, vNorms, ez)::Vector{Bool} =
        (_columnNorms(P) .<= _dependenceThreshold(RealT) .* vNorms) .|
        .!(ez .> 0)

    R = copyto!(_scratch(workspace, :recurrenceErrors, rhs, eltype(rhs),
                         size(rhs)...), rhs)
    γhost = coarse(R)
    γ = _onDeviceOf(Z, γhost)                # y₀ = Z E⁻¹ Zᴴ rhs
    multiply!(X, Z, γ, true, true)
    # The error the coarse solve leaves, rhs − AZγ, is resolved only above
    # the rounding of its own formation, k + 1 terms that cancel; at or
    # below it there is nothing left to iterate on (a size that is not
    # finite sets no such level). The columns count one by one, their
    # coefficients being of the solution's size.
    terms = vec(transpose(_columnNorms(AZ)) * abs.(γhost))
    rounding = map(r -> isfinite(r) ? r : zero(r),
                   (size(Z, 2) + 1) * eps(RealT) .*
                   (_columnNorms(R) .+ terms))
    multiply!(R, AZ, γ, -1, true)
    # The coarse solve is as accurate as E allows. Where the error it
    # leaves holds AZ times the error of γ, far above the rounding of the
    # subtraction, where it should be orthogonal to Z, a second coarse
    # solve finds that part, and where it is most of what is left it is
    # applied: one step of iterative refinement, which the iteration's own
    # corrections would take only after a step along a direction made of
    # that error.
    AP = _scratch(workspace, :directionProducts, rhs, TZ, size(rhs)...)
    δγ = coarse(R)
    multiply!(AP, AZ, _onDeviceOf(Z, δγ))
    refined = _columnNorms(AP) .> _columnNorms(R) ./ 2
    if any(refined)
        δγ = _onDeviceOf(Z, δγ .* transpose(refined))
        multiply!(X, Z, δγ, true, true)
        multiply!(R, AZ, δγ, -1, true)
    end
    V = _precondition!(_scratch(workspace, :preconditioned, rhs, TZ,
                                size(rhs)...), R, setup, q, workspace)
    vNorms = _columnNorms(V)
    P = copyto!(_scratch(workspace, :directions, rhs, TZ, size(rhs)...),
                project!(V))
    ez = real.(_columnDots(R, V))
    # Relative to the errors left after the coarse solve, which the
    # iteration works on.
    targetNorms = _columnNorms(R)
    active = (targetNorms .> rounding) .& .!spent(P, vNorms, ez)
    status = any(active) ? :maxIterations : :converged
    direction = nothing
    iterations = 0
    while any(active) && iterations < method.maxIterations
        iterations += 1
        applyA!(AP, q, P)
        products += m
        curvature = real.(_columnDots(P, AP))
        lengths² = _columnNorms(P) .^ 2
        stop, direction = _curvatureStop(curvature, lengths², active, P,
                                         method.curvatureTolerance *
                                         RealT(normA))
        stop === nothing || ((status = stop); break)
        stepLength = _deviceRow(X, [active[k] ? ez[k] / curvature[k] :
                                                zero(RealT) for k in 1:m])
        X .+= P .* stepLength
        R .-= AP .* stepLength
        γ = _onDeviceOf(Z, coarse(R) .* transpose(active))
        multiply!(X, Z, γ, true, true)
        multiply!(R, AZ, γ, -1, true)
        active .&= _columnNorms(R) .> max.(method.tolerance .* targetNorms,
                                           rounding)
        if !any(active)
            status = :converged
            break
        end
        _precondition!(V, R, setup, q, workspace)
        vNorms = _columnNorms(V)
        project!(V)
        ezNext = real.(_columnDots(R, V))
        conjugation = [active[k] ? ezNext[k] / ez[k] : zero(RealT)
                       for k in 1:m]
        P .= V .+ P .* _deviceRow(X, conjugation)
        ez = ezNext
        active .&= .!spent(P, vNorms, ez)
        if !any(active)
            status = :converged
            break
        end
    end

    # Certificates from the true errors, not the recurrence.
    return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, status,
                     iterations, products, direction, factor, workspace,
                     _cgDetails(setup))
end

# The space conjugate gradients deflate (`_deflatedCGSolve!`; developer
# notes §7): a caller's directions (`deflation`, or nothing), which
# `_callerDirections` turns into Ritz vectors Q̃ of A. The coarse basis is
# Z = Q̃ with AZ, the coarse matrix E = ZᴴAZ the diagonal of their Ritz
# values θ, and `negative` a caller's unit direction of negative curvature,
# which ends the solve, or nothing. Nothing when there is nothing to
# deflate. Returns the pair (space, the products the setup took).
function _deflationSpace(method::ConjugateGradient, q::Quadratic{T},
                         normA::Real, directions)::Tuple where {T}
    directions === nothing && return nothing, 0
    caller = _callerDirections(method, q, directions, real(T)(normA))
    caller === nothing && return nothing, 0
    (isempty(caller.θ) && caller.negative === nothing) &&
        return nothing, caller.products
    E = Matrix(Diagonal(eltype(caller.Q).(caller.θ)))
    return (; Z = caller.Q, AZ = caller.AQ, E, negative = caller.negative),
           caller.products
end

# The caller's directions Q for `_deflationSpace` (developer notes §7):
# given an orthonormal basis of their span (unit columns, then the Gram
# matrix's eigenvectors twice, dropping directions dependent to
# `_dependenceThreshold`), and replaced by the Ritz vectors of A in it, with
# their Ritz values θ. Those with θ > flat = curvatureTolerance·scale are
# kept, as Q̃ and AQ̃ with θ; a θ < −flat proves A indefinite to the products'
# rounding, and its unit Ritz vector is `negative`; those between, unresolved,
# are dropped. Also the products taken. Nothing for an empty space.
function _callerDirections(method::ConjugateGradient, q::Quadratic{T},
                           directions::AbstractVecOrMat,
                           scale::Real)::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    TQ = promote_type(T, eltype(directions))
    Q = copyto!(similar(directions, TQ, q.n, size(directions, 2)),
                directions)
    size(Q, 2) == 0 && return nothing
    Q = _orthonormalColumns(Q)
    Q === nothing && return nothing
    AQ = applyA!(similar(Q), q, Q)
    products = size(Q, 2)
    θ, V = _rayleighRitz(Q, AQ)
    flat = RealT(method.curvatureTolerance) * RealT(scale)
    negative = nothing
    if θ[1] < -flat                         # ascending: the most negative
        w = multiply(Q, _onDeviceOf(Q, V[:, 1:1]))
        negative = vec(w ./ sqrt(sum(abs2, w)))
    end
    kept = findall(>(flat), θ)
    Vkept = _onDeviceOf(Q, V[:, kept])
    return (; Q = multiply(Q, Vkept), AQ = multiply(AQ, Vkept),
            θ = θ[kept], negative, products)
end

# An orthonormal basis of the span of the columns of Q, on its device: unit
# columns (zero and non-finite ones dropped), then the Gram matrix's
# eigenvectors twice, as in Cholesky QR's second step (developer notes §10),
# dropping the directions dependent to `_dependenceThreshold`. Nothing for an
# empty span.
function _orthonormalColumns(Q::AbstractMatrix
                             )::Union{Nothing, AbstractMatrix}
    RealT = real(eltype(Q))
    norms = _columnNorms(Q)
    nonzero = findall(x -> isfinite(x) && x > 0, norms)
    isempty(nonzero) && return nothing
    Q = Q[:, _indexSet(Q, nonzero)] ./ _deviceRow(Q, norms[nonzero])
    for pass in 1:2
        G = Array(multiply(Q', Q))
        values, vectors = hermitianEigen((G + G') / 2)
        keep = findall(>(_dependenceThreshold(RealT) *
                         maximum(values; init = zero(RealT))), values)
        isempty(keep) && return nothing
        Q = multiply(Q, _onDeviceOf(
            Q, vectors[:, keep] ./ transpose(sqrt.(values[keep]))))
    end
    return Q
end

# The stiff columns conjugate gradients hold as equalities (`_stiffHeld`;
# developer notes §7): the compressed factor columns u₊ᵢ (developer notes §6)
# with |Λᵢ|‖u₊ᵢ‖² ≥ stiffness·d_max, whose products with a direction round at
# about ε|Λᵢ|‖u₊ᵢ‖², beyond what the rest of A resolves, those of all groups
# on a rough basis of them (developer notes §6, "The columns' basis"):
# columns of different groups may depend on each other, as a constraint's do
# with those of its parts on their own blocks. Returns the basis Z (n × k) on
# the device; on the host its Gram matrix ZᴴZ, the offsets β_Z, the core and
# the vector c with which yᴴCy + 2 Re(yᴴc), C the core and y = Zᴴx + β_Z, is
# the stiff columns' part up to a constant (zero where their offsets agree);
# and for `_restRightHandSide!` the compression, the stiff columns'
# positions and every column's offset.
# Nothing when no column is stiff, without a factored part, or with rule
# parts; `(; refused)` when ZᴴZ is singular to coreTolerance all the same or
# not finite.
# `gram`: the Gram matrix of q's factor groups, stacked (`_stackedGram`),
# from a caller that holds it, or nothing.
function _stiffColumns(method::ConjugateGradient, q::Quadratic{T},
                       normA::Real, gram::Union{Nothing, Matrix} = nothing
                       )::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (isfinite(method.stiffness) && q.lowRank !== nothing &&
     q.rules === nothing) || return nothing
    pointwiseNorm = _pointwiseNorm(q)
    dScale = pointwiseNorm > 0 ? pointwiseNorm : RealT(normA)
    # The compression with the scales given, the caller's bound on ‖A‖ and
    # the test's d_max: it decides nothing by them (each decision is
    # relative to its own group's scale, developer notes §6) and nothing
    # here reads them back, where finding them takes the largest
    # eigenvalue of the Gram matrix of every column stacked, O(p³) for p
    # columns (all but 0.1 s of 6 s at p = 3 700: developer notes §7).
    compressed = _compress(q, method.coreTolerance; bracket = false,
                           normA = RealT(normA), dMax = dScale,
                           keptGram = gram === nothing ? nothing : (; gram))
    p = length(compressed.Λhost)
    p == 0 && return nothing
    weights, norms = zeros(RealT, p), zeros(RealT, p)
    offsets = zeros(eltype(compressed.prototype), p)
    for group in compressed.groups
        norms[group.columns] .= _columnNorms(group.U)
        weights[group.columns] .= abs.(compressed.Λhost[group.columns]) .*
                                  norms[group.columns] .^ 2
        offsets[group.columns] .= Array(group.β)
    end
    stiff = findall(>=(RealT(method.stiffness) * dScale), weights)
    isempty(stiff) && return nothing
    k = length(stiff)
    # The stiff columns, each times a power of two that brings its norm into
    # [1/2, 1): exactly, and so that their Gram matrix is finite where the
    # columns' own overflows (subset-sum weights of 30 bits in Float32;
    # developer notes §7) and tells how near they are to dependent whatever
    # their lengths: a column that stands alone in its core keeps its own,
    # one of a factored component has about one. Their offsets and cores
    # scale with them.
    units = inv.(_powerOfTwo.(norms[stiff]) .* 2)
    selection = zeros(eltype(compressed.prototype), p, k)
    for (j, i) in enumerate(stiff)
        selection[i, j] = units[j]
    end
    TZ = promote_type(T, eltype(compressed.prototype))
    columns = _factorTimes!(similar(compressed.prototype, TZ, q.n, k),
                            compressed, selection)
    products = Array(multiply(columns', columns))
    products = (products + products') / 2
    all(isfinite, products) || return (; refused = true)
    core = Matrix{TZ}(Diagonal(compressed.Λhost[stiff] ./ units .^ 2))
    (; U, gram, C, β, c, left) = _apartColumns(columns, products, core,
                                               TZ.(units .* offsets[stiff]))
    # What is left of a column that others hold is not stiff by itself, and
    # gives its offset to c: at its unit norm the offset is huge, and the point
    # where its argument vanishes far away. Of a size with the rounding of the
    # columns, which the compression rotates and equalities project, it is
    # none, and may lie along the equalities themselves.
    soft = abs.(real.(diag(C))) .< RealT(method.stiffness) * dScale
    βZ = ifelse.(soft, zero(β), β)
    c .+= C * (β .- βZ)
    held = findall(.!(soft .& (left .<= 100 * eps(RealT))))
    gramZ = gram[held, held]
    # Columns that their own Gram matrix does not resolve would do harm: then
    # none is held.
    values = abs.(hermitianEigen(gramZ)[1])
    minimum(values) > method.coreTolerance * maximum(values) ||
        return (; refused = true)
    return (; Z = length(held) == length(soft) ? U : U[:, _indexSet(U, held)],
            gramZ, βZ = βZ[held], core = C[held, held], c = c[held],
            compressed, stiff, offsets)
end

# The Gram matrix of q's factor groups without its equality groups, stacked,
# from that of all of them (`_KeptGram`); nothing for nothing.
_softGram(q::Quadratic, ::Nothing)::Nothing = nothing
function _softGram(q::Quadratic, kept::_KeptGram)::Matrix
    rows = Int[i for (group, range) in zip(q.lowRank,
                                           _groupColumns(q.lowRank))
               if !group.hard for i in range]
    return kept.gram[rows, rows]
end

# The stationarity error of solve(q) at x_p, where the stiff columns'
# factored arguments vanish (`_stiffHeldSolve!`), formed from the
# compression with those terms left out: b − (D + Ξ)x_p − ρ −
# Σᵢ u₊ᵢΛᵢ(u₊ᵢᴴx_p + β₊ᵢ) over the other columns i, ρ the compression's
# remainder. Leaving them out perturbs the stiff offsets by the rounding of
# Zᴴx_p, where the raw form's evaluation of the stiff arguments adds that
# rounding, of size ε‖A‖‖x_p‖, along Z to the right-hand side. Where their
# offsets disagree they leave Zρ there (`_stiffHeld`), of the rest's size,
# ρ = `left`. Into E.
function _restRightHandSide!(E::AbstractMatrix, q::Quadratic,
                             Xp::AbstractMatrix, columns::NamedTuple,
                             workspace::Workspace)::AbstractMatrix
    (; Z, left, compressed, stiff, offsets) = columns
    _pointwiseErrors!(E, q, Xp)
    compressed.remainder === nothing || (E .-= compressed.remainder)
    all(iszero, left) ||
        multiply!(E, Z, _onDeviceOf(Z, left), -1, true)
    ζ = zeros(eltype(offsets), length(offsets), 1)
    for group in compressed.groups
        ζ[group.columns, :] .= Array(_measure(compressed.layout, group, Xp))
    end
    coefficients = compressed.Λhost .* (ζ .+ offsets)
    coefficients[stiff, :] .= 0
    terms = _scratch(workspace, :deflatedTerms, E, eltype(E), size(E)...)
    E .-= _factorTimes!(terms, compressed, coefficients)
    q.b === nothing || (E .+= q.b)
    return E
end

# -----------------------------------------------------------------------------
# Stiff columns held as equalities
# -----------------------------------------------------------------------------

# A's stiff columns held as the equalities they are in the limit, with
# their finite cores kept exactly (developer notes §7, "Stiff columns
# held"). With Z a basis of the stiff columns and Λ_Z their core on it
# (`_stiffColumns`), A = A_r + ZΛ_ZZᴴ, and A y = r is
#
#     A_r y + Z η = r,    Zᴴy = t,    η = Λ_Z t:
#
# an equality whose right-hand side its own multiplier η gives. Write
# y = y′ + Z̃t with Z̃ = Z(ZᴴZ)⁻¹, so that Zᴴy′ = 0. The equations along Z̃
# give t, E t = Z̃ᴴr − Cᴴy′, with C = A_rZ̃ and E = Z̃ᴴA_rZ̃ + Λ_Z (k × k: the
# stiff core, which may be singular where columns' cores cancel, and a term
# of the rest's size); those on the directions Zᴴy′ = 0 are then
#
#     (A_r − C E⁻¹Cᴴ) y′ = r − C E⁻¹Z̃ᴴr,
#
# the system of a quadratic held to the equalities Zᴴy′ = 0 whose operator
# is the rest of A less a term of rank k, of the size of ‖A_r‖²/‖Λ_Z‖, with
# no stiff column in it. Conjugate gradients solve it as they solve any
# quadratic held to equalities (src/solve/restricted.jl), their
# preconditioner held to the directions, and no product passes through a
# stiff column, so that nothing rounds at the stiff columns' scale. A_r is
# the pointwise part with the compression's columns (§6), the stiff ones'
# cores set to zero, group by group on their supports.
#
# A quadratic held to equalities of its own, Fᴴx + φ = 0, takes the stiff
# columns into them. Everything is then on S: the stiff test and the
# columns are those of the factor groups taken onto F's directions, P_FU_g
# with the offsets at x₀, as the restricted quadratic holds them
# (`_groupsOnDirections`), so that a column the equalities hold already (it
# lies in their span) has no weight left and is none of Z, and one they
# leave stiff enters with what it keeps on S. Z lies there, Z̃ = Z(ZᴴZ)⁻¹
# with it, the equations are the same, and the held system is on the
# directions of F and Z together, two sets of columns orthogonal to each
# other.
#
# E is A on Z̃'s span, Z̃ᴴAZ̃, and the held operator its Schur complement,
# so that A's inertia (on F's directions) is E's plus the held operator's
# on the complement: a negative eigenvalue of E, as a stiff column of
# negative core gives, is a negative curvature of A along Z̃v for its
# vector v, known before any iteration (`negative`, the unit direction).
#
# Returns that held quadratic with Z̃, C, E, the stiff columns' record
# (`_stiffColumns`, of q itself or of its groups on S, `bare`), F's
# projector (`projector`, from a caller that holds it) and q (`source`);
# or the direction of negative curvature that E holds, with the record; or
# nothing: where no column is stiff (or `stiffness` is Inf), where E is
# singular to coreTolerance, and on a quadratic with rule parts or mixed
# fields (a mixed one's solves run on its realification). The iteration
# then meets the columns as they are. In single precision, whose coreTolerance
# is no small number, a singular E is that of stiff columns whose cores
# cancel to some 10⁻⁵ or less, and the iteration would lose what they leave:
# the solve is made in double instead (`(; refused)`, with ‖A‖ and the
# projector; `_stiffHeldSolve!`). `gram`, the Gram matrix of q's factor
# groups from a caller that keeps it (`_keptGram!`), spares forming it for
# ‖A‖ and for the columns as given.
function _stiffHeld(method::ConjugateGradient, q::Quadratic{T},
                    plan::Union{Nothing, BlockPlan}; projector = nothing,
                    gram::Union{Nothing, _KeptGram} = nothing
                    )::Union{Nothing, NamedTuple} where {T}
    RealT = real(T)
    (isfinite(method.stiffness) && q.rules === nothing && !isMixed(q)) ||
        return nothing
    equalities = _hasEqualities(q)
    d = q.D === nothing ? nothing : q.D.diag
    if equalities
        # No column is stiff on S that is not stiff as given (a group's
        # operator on the directions is a compression of its own): the
        # test of the columns as given spares the projection where it
        # finds none, as it mostly does.
        raw = LowRank[group for group in q.lowRank if !group.hard]
        normA = RealT(_cgNorm(q, nothing, gram))
        (isempty(raw) ||
         _stiffColumns(method, _withCouplingsOf(q; D = d, lowRank = raw),
                       normA, _softGram(q, gram)) === nothing) &&
            return nothing
        # On S: q's factor groups on the equalities' directions, with
        # their offsets at x₀, the point of least norm on S.
        projector === nothing && (projector = _independentProjector(q))
        x₀ = _ontoEqualities!(_zerosLike(_prototype(q), T, q.n, 1),
                              projector, true)
        soft = _groupsOnDirections(
            q, projector, x₀, any(!iszero, _equalityOffsets(projector)))
        bare = _withCouplingsOf(q; b = q.b,
                                D = _shiftedDiagonal(q, nothing),
                                lowRank = isempty(soft) ? nothing : soft)
        hard = LowRank[group for group in q.lowRank if group.hard]
        stiff = _stiffColumns(method, bare, normA)
    else
        bare, projector, hard = q, nothing, LowRank[]
        normA = RealT(_cgNorm(q, plan, gram))
        stiff = _stiffColumns(method, bare, normA,
                              gram === nothing ? nothing : gram.gram)
    end
    stiff === nothing && return nothing
    refused = _extendedType(RealT) === Float64 ?
              (; refused = true, normA, projector) : nothing
    haskey(stiff, :refused) && return refused
    (; Z, gramZ, compressed) = stiff
    Λ = compressed.Λhost
    Ztilde = multiply(Z, _onDeviceOf(Z, inv(gramZ)))
    # The rest of A as a quadratic: the compression's groups with the stiff
    # columns' cores at zero.
    kept = copy(Λ)
    kept[stiff.stiff] .= 0
    groups = LowRank[]
    for group in compressed.groups
        all(iszero, kept[group.columns]) && continue
        core = _onDeviceOf(group.U, Matrix(Diagonal(kept[group.columns])))
        push!(groups, LowRank(group.U, fill!(similar(group.β), 0), core;
                              support = group.support))
    end
    rest = _withCouplingsOf(q; D = d,
                            lowRank = isempty(groups) ? nothing : groups)
    C = applyA!(similar(Ztilde), rest, Ztilde)
    Eᵣ = Array(multiply(Ztilde', C))
    Eᵣ = (Eᵣ + Eᵣ') / 2
    E = Eᵣ + stiff.core
    all(isfinite, E) || return refused
    # Judged and inverted with its diagonal near one, since the stiff cores
    # may lie any number of orders apart.
    N = _columnScales(abs.(E))
    values, vectors = hermitianEigen(E ./ (N .* transpose(N)))
    level = method.coreTolerance * maximum(abs, values)
    if minimum(values) < -level
        v = reshape(eltype(Ztilde).(vectors[:, argmin(values)] ./ N), :, 1)
        negative = vec(multiply(Ztilde, _onDeviceOf(Ztilde, v)))
        negative ./= sqrt(sum(abs2, negative))
        return (; negative, stiff, normA, projector)
    end
    minimum(values) > level || return refused
    Einverse = inv(E ./ (N .* transpose(N)))
    Einverse = (Einverse + Einverse') ./ (2 .* N .* transpose(N))
    all(isfinite, Einverse) || return refused
    push!(groups, LowRank(C, _onDeviceOf(C, -Einverse)))
    # The point x_p: where the stiff offsets disagree (c ≠ 0) no point makes
    # every argument zero, but at Zᴴx + β_Z = −E⁻¹c the stiff terms add up
    # to Zρ with ρ = c − Λ_ZE⁻¹c = Z̃ᴴA_rZ̃ E⁻¹c, of the rest's size.
    τ = Einverse * stiff.c
    stiff = merge(stiff, (; βZ = stiff.βZ + τ,
                          left = reshape(Eᵣ * τ, :, 1)))
    # The equalities: q's own with their offsets, and the stiff columns,
    # beside them with theirs, so that the point of least norm on all of
    # them is x_p (`_stiffHeldSolve!`).
    append!(groups, hard)
    push!(groups, equalities ?
          Equalities(Z, _onDeviceOf(Z, eltype(Z).(stiff.βZ))) :
          Equalities(Z))
    quadratic = _withCouplingsOf(q; D = d, lowRank = groups)
    return (; stiff, Ztilde, C, E, quadratic, normA, bare, projector,
            source = q,
            restricted = _restricted(quadratic,
                                     _equalityProjector(quadratic)))
end

# X + y, y the solution of A y = R by the held system (`_stiffHeld`): y′ by
# the inner solve on its restricted quadratic (as `_heldSolve!`, whose
# certificate of that system is not asked for), or with the wall's span by
# its elimination on the held quadratic (`wall`, the setup of that
# elimination: `_spanSolve!`; `measured`, the span's coefficients of R where
# the caller has them), t from its own equation, and y = y′ + Z̃t. Returns
# the inner solve's result, with the products of the restricted quadratic's
# set-up (`countSetup`) and its direction taken to A's.
function _addHeldSolution!(X::AbstractMatrix, held::NamedTuple,
                           method::ConjugateGradient, R::AbstractMatrix,
                           workspace::Workspace; deflation, countSetup::Bool,
                           kept, wall, correction::Bool,
                           measured::Union{Nothing, AbstractMatrix}
                           )::SolveResult
    (; stiff, Ztilde, C, E, restricted) = held
    onDevice(A) = _onDeviceOf(stiff.Z, A)
    # The right-hand side of the held system, r − C E⁻¹Z̃ᴴr.
    along = Array(multiply(Ztilde', R))
    Rheld = copyto!(_scratch(workspace, :stiffHeldRhs, R, eltype(R),
                             size(R)...), R)
    multiply!(Rheld, C, onDevice(E \ along), -1, true)
    Y = _scratch(workspace, :stiffHeldSolution, X, eltype(X), size(X)...)
    within = _withFields(method; stiffness = Inf)
    below = _subWorkspace(workspace, :stiffHeld)
    inner = wall === nothing ?
            _solve!(within, restricted.quadratic, Y,
                    _onDirections(restricted, Rheld), below;
                    deflation = _onDirections(restricted, deflation),
                    _heldKeyword(method, restricted)..., kept) :
            _spanSolve!(Y, wall, held.quadratic, Rheld, below;
                        method = within, deflation, countSetup, correction,
                        measured = measured === nothing ?
                                   _spanMeasure(wall, R) : measured)
    _ontoEqualities!(Y, restricted.projector, false)
    t = E \ (along .- Array(multiply(C', Y)))
    X .+= Y
    multiply!(X, Ztilde, onDevice(t), true, true)
    direction = inner.direction
    if direction !== nothing
        # Onto the held system's directions first, where it is one of the
        # held operator's (the iteration's operator is the restricted
        # quadratic's, σ off them, and what its direction keeps there the
        # stiff columns would weigh: `_heldResult` does the same).
        p = _ontoEqualities!(reshape(copy(direction), :, 1),
                             restricted.projector, false)
        multiply!(p, Ztilde, onDevice(E \ Array(multiply(C', p))), -1, true)
        direction = vec(p ./ sqrt(sum(abs2, p)))
    end
    return _withFields(inner; direction,
                       products = inner.products +
                                  (countSetup ? restricted.products : 0))
end

# solve(q) (`W === nothing`) or solve(q, W) with the stiff columns held as
# equalities (`_stiffHeld`): the held system solved for y′, t from its own
# equation, y = y′ + Z̃t. solve(q) starts from x_p, where the stiff columns'
# factored arguments vanish (and q's own equalities hold, where it has
# some: the point of least norm on all of them), and solves for the
# stationarity error there, formed without the stiff terms
# (`_restRightHandSide!`), so that the stiff offsets enter no right-hand
# side. The inner solve meets no stiff column (there is none left) and
# deflates the caller's directions. With `wall`, the setup of the wall's
# span eliminated on the held quadratic (`_wallSetup`, src/solve/wall.jl:
# "Stiff columns first"), the inner solve is that elimination's
# (`_spanSolve!`; for a refinement's `correction` its complement's part
# alone), with what the setup keeps of its set-up, and `kept` is not read.
# The span's coefficients are then read here, of q's own right-hand sides,
# since the setup's V is A-orthogonal to the stiff columns (`_stiffInSpan`):
# the caller's as they are given, and the stationary point's from the
# extended precision (the setup's `offsets`).
# A direction of negative curvature p of the held operator, the inner
# solve's taken onto the held system's directions, is one of A's as
# p − Z̃E⁻¹Cᴴp. The certificates are those of every conjugate-gradient
# solve, from the true errors of the solution in q (`_cgResult`; on the
# directions of q's own equalities, with their error, as `_heldResult`
# states them), and the products are the set-up's (C, the stationarity
# error and the restricted quadratic's, with `countSetup`), the inner
# solve's with its own certificate, and this one's; `details.stiffColumns`
# holds the number of columns held. Where E holds a direction of negative
# curvature the solve ends with it before any iteration, as the deflated
# solve does for a caller's direction (`_negativeCurvatureSolve!`): the
# solution zero (on q's own equalities, the point of least norm), whose
# residual is the right-hand side's.
#
# The columns of different groups may depend on each other, and then the
# terms of the groups cancel, at x_p or in the solution, by more than the
# working precision holds (developer notes §6, "Terms that cancel"): the
# error at x_p is then taken in twice that precision, from `given`, the
# quadratic whose solved form q is (`_errorsWhereCancelled!`), and in single
# precision the solve is made in double (`_solvedInDouble`), as it is, before
# any iteration, where single precision cannot hold the columns
# (`held.refused`).
function _stiffHeldSolve!(Xout::AbstractVecOrMat, held::NamedTuple,
                          method::ConjugateGradient, q::Quadratic{T}, W,
                          workspace::Workspace; deflation = nothing,
                          countSetup::Bool = false,
                          kept::Union{Nothing, _CGKept} = nothing,
                          wall::Union{Nothing, _WallSetup} = nothing,
                          correction::Bool = false, given::Quadratic = q
                          )::SolveResult where {T}
    if haskey(held, :negative)
        X = fill!(_asMatrix(Xout), 0)
        offsets = W === nothing
        _ontoEqualities!(X, held.projector, offsets)
        errors = _ontoEqualities!(
            _solveErrors!(_scratch(workspace, :errors, X,
                                   promote_type(T, eltype(X)), size(X)...),
                          q, X, _columns(q, W)), held.projector, false)
        residuals = _residuals(errors, X, held.normA, _columnNorms(errors))
        k = size(held.stiff.Z, 2)
        return SolveResult(Xout, :negativeCurvature,
                           Float64(maximum(residuals; init = 0.0)), 0,
                           (countSetup ? k : 0) + size(X, 2), held.negative,
                           nothing, 0.0, nothing,
                           _equalityError(X, held.projector, offsets), 0,
                           (; stiffColumns = k))
    end
    (; normA, projector) = held
    Wmatrix = _columns(q, W)
    X = fill!(_asMatrix(Xout), 0)
    offsets = W === nothing
    rhs = offsets ? _stationaryRightHandSide!(
              _scratch(workspace, :stationaryRhs, _prototype(q), T, q.n), q) :
          Wmatrix
    rhsNorms = offsets ? [norm(rhs)] : _columnNorms(rhs)
    _finiteRightHandSide(rhsNorms, rhs) ||
        return _nonFiniteSolve(Xout, nothing)
    inner, products = haskey(held, :refused) ? (nothing, 0) :
                      _heldInPlace!(X, held, method, q, Wmatrix, workspace;
                                    deflation, countSetup, kept, wall,
                                    correction, given)
    if inner === nothing
        # (Compiled when a solve first comes to it, as in
        # `_refineCancelled!`.)
        inDouble = Base.inferencebarrier(_solvedInDouble)
        inner = inDouble(method, given, Wmatrix,
                         wall === nothing ? nothing : _spanColumns(wall),
                         deflation)::SolveResult
        products += inner.products
        X .= eltype(X).(_asMatrix(inner.x))
    end
    direction = inner.direction === nothing ? nothing :
                _copyAs(eltype(X), inner.direction)
    projector === nothing &&
        return _cgResult(Xout, X, q, Wmatrix, normA, rhsNorms, inner.status,
                         inner.iterations, products, direction, nothing,
                         workspace, inner.details)
    # On q's own equalities: the certificates on their directions.
    _ontoEqualities!(X, projector, offsets)
    errors = _ontoEqualities!(
        _solveErrors!(_scratch(workspace, :heldErrors, X,
                               promote_type(T, eltype(X)), size(X)...),
                      q, X, Wmatrix), projector, false)
    residuals = _residuals(errors, X, normA, rhsNorms)
    finite = all(isfinite, residuals)
    status = inner.status === :converged && !finite ? :singular :
             inner.status
    return SolveResult(Xout, status,
                       finite ? Float64(maximum(residuals; init = 0.0)) : Inf,
                       inner.iterations, products + size(X, 2), direction,
                       nothing, 0.0, nothing,
                       finite ? _equalityError(X, projector, offsets) : Inf,
                       0, inner.details)
end

# The solution of `_stiffHeldSolve!` by the columns held, into X (zeros at
# the start), in the working precision: the inner solve's result with
# `details.stiffColumns`, and the products taken. Nothing for the result
# where single precision loses the digits, at x_p or in the solution (a
# refinement's `correction` is no solution of q's and is not measured).
function _heldInPlace!(X::AbstractMatrix, held::NamedTuple,
                       method::ConjugateGradient, q::Quadratic{T}, Wmatrix,
                       workspace::Workspace; deflation, countSetup::Bool,
                       kept, wall, correction::Bool, given::Quadratic
                       )::Tuple{Union{Nothing, SolveResult}, Int} where {T}
    (; stiff, bare, projector, restricted) = held
    (; Z, gramZ, βZ) = stiff
    k = size(Z, 2)
    products = countSetup ? k : 0
    single = !correction && _extendedType(real(eltype(X))) === Float64
    offsets = Wmatrix === nothing
    linear = offsets ? _linearColumn(q) : Wmatrix
    cancellation()::Real =
        _largestRatio(_cancellation(q, X, linear, offsets))
    R, measured = Wmatrix, nothing
    if offsets
        projector === nothing ?
            multiply!(X, Z, _onDeviceOf(Z, reshape(-solveLU(gramZ, βZ), :,
                                                   1))) :
            _ontoEqualities!(X, restricted.projector, true)
        ratio = cancellation()
        cancelled = ratio > _CANCELLED
        single && cancelled && return nothing, products
        R = _scratch(workspace, :shiftedRhs, X, promote_type(T, eltype(X)),
                     size(X)...)
        cancelled ?
            Base.inferencebarrier(_errorsWhereCancelled!)(R, X, held, given,
                                                          ratio) :
            _restRightHandSide!(R, bare, X, stiff, workspace)
        products += 1
        # (The setup's own coefficients are those of the error at x_p
        # without the stiff terms.)
        cancelled || wall === nothing ||
            (measured = _asMatrix(wall.offsets))
    end
    inner = _addHeldSolution!(X, held, method, R, workspace; deflation,
                              countSetup, kept, wall, correction, measured)
    products += inner.products
    single && inner.status === :converged && cancellation() > _CANCELLED &&
        return nothing, products
    return _withFields(inner; details = merge(inner.details,
                                              (; stiffColumns = k))), products
end

# Where a conjugate gradient iteration stops on a direction's curvature
# pᴴAp, among the active columns: (:negativeCurvature, the unit direction)
# where pᴴAp < −flat·‖p‖², which proves A indefinite to the products'
# rounding; (:unresolvedCurvature, nothing) where |pᴴAp| ≤ flat·‖p‖², a
# curvature the products cannot resolve; (nothing, nothing) otherwise. Of
# several negative ones, the direction of the column first by `rank` (the
# right-hand sides' order, for a block that keeps its columns in another).
function _curvatureStop(curvature::AbstractVector, lengths²::AbstractVector,
                        active::AbstractVector, P::AbstractMatrix,
                        flat::Real; rank = eachindex(curvature))::Tuple
    negative = filter(k -> active[k] && curvature[k] < -flat * lengths²[k],
                      eachindex(curvature))
    if !isempty(negative)
        j = negative[argmin(rank[negative])]
        return :negativeCurvature, vec(P[:, j:j]) ./ sqrt(lengths²[j])
    end
    any(k -> active[k] && curvature[k] <= flat * lengths²[k],
        eachindex(curvature)) && return :unresolvedCurvature, nothing
    return nothing, nothing
end

# Z = M⁻¹E for the preconditioner of `setup` (`_cgSetup`): E itself without
# one, |D|⁻¹E, or with couplings T⁻ᴴ|D_T|⁻¹T⁻¹E, the inner factor in the
# workspace. Its arrays there keep `capacity` columns, of which E's are used,
# so that a caller whose block of columns shrinks (`_cgIteration!`) keeps
# one of each. On the restricted quadratic of one held to equalities, M
# held to their directions where the setup holds it (`_preconditionHeld!`,
# src/solve/restricted.jl), around M⁻¹ as it is.
function _precondition!(Z::AbstractMatrix, E::AbstractMatrix,
                        setup::_CGSetup, q::Quadratic, workspace::Workspace;
                        capacity::Integer = size(E, 2))::AbstractMatrix
    setup.held isa _HeldPreconditioner ||
        return _preconditionBare!(Z, E, setup, q, workspace; capacity)
    bare!(Z, E)::AbstractMatrix =
        _preconditionBare!(Z, E, setup, q, workspace; capacity)
    return _preconditionHeld!(Z, E, setup.held, bare!, workspace; capacity)
end

# M⁻¹E for the preconditioner as it is given (`_precondition!`): the
# package rows', and each rule block's own.
function _preconditionBare!(Z::AbstractMatrix, E::AbstractMatrix,
                            setup::_CGSetup, q::Quadratic,
                            workspace::Workspace;
                            capacity::Integer = size(E, 2))::AbstractMatrix
    setup.columns isa _ColumnsPreconditioner &&
        return _preconditionColumns!(Z, E, setup.columns)
    _preconditionPackage!(Z, E, setup, q, workspace; capacity)
    setup.rules === nothing || _preconditionRules!(Z, E, setup.rules)
    return Z
end

# M⁻¹E for the preconditioner that keeps columns of the factored part
# (`_ColumnsPreconditioner`): the thinned quadratic's direct solve of the
# columns E, in its own workspace.
_preconditionColumns!(Z::AbstractMatrix, E::AbstractMatrix,
                      kept::_ColumnsPreconditioner)::AbstractMatrix =
    _setupSolve!(Z, kept.setup, kept.quadratic, E, false, kept.workspace)

# The package rows of `_precondition!` (all rows without rules).
function _preconditionPackage!(Z::AbstractMatrix, E::AbstractMatrix,
                               setup::_CGSetup, q::Quadratic,
                               workspace::Workspace;
                               capacity::Integer = size(E, 2)
                               )::AbstractMatrix
    (; factor, Minv) = setup
    Minv === nothing && return (Z .= E)
    factor === nothing && return (Z .= Minv .* E)
    inner = _scratch(workspace, :preconditionerInner, E,
                     _transformEltype(factor, E), size(E, 1),
                     max(capacity, size(E, 2)))
    size(inner, 2) == size(E, 2) || (inner = view(inner, :, axes(E, 2)))
    inner .= Minv .* _transform!(inner, factor, q.pointwise, E, :inverse,
                                 workspace; capacity)
    return _transform!(Z, factor, q.pointwise, inner, :inverseAdjoint,
                       workspace; capacity)
end

# The element type of M⁻¹E: Minv is real and keeps E's, and the factor basis
# may promote it; held to equalities' directions, with their columns'.
function _preconditionedEltype(setup::_CGSetup, E::AbstractArray)::Type
    (; factor, Minv, held, columns) = setup
    bare = columns isa _ColumnsPreconditioner ?
           _setupEltype(columns.setup, E) :
           Minv === nothing ? eltype(E) :
           factor === nothing ? promote_type(eltype(Minv), eltype(E)) :
           _transformEltype(factor, _transformEltype(factor, E))
    return held isa _HeldPreconditioner ?
           promote_type(bare, eltype(held.V)) : bare
end

# =============================================================================
# Preconditioned Lanczos
# =============================================================================

function _definiteCheck(method::PreconditionedLanczos, q::Quadratic{T},
                        warmStart, rng, workspace::Workspace,
                        restricted::Union{Nothing, _Restricted} = nothing;
                        held::Union{Nothing, _Restricted} = nothing
                        )::EigenResult where {T}
    # Held to equalities: on the restricted quadratic
    # (src/solve/restricted.jl), the caller's when it keeps it. That check
    # comes back here with the restricted quadratic for q and, as `held`,
    # what restricts it: the congruence is held to the equalities'
    # directions (`_heldCongruence`).
    _hasEqualities(q) &&
        return _heldCheck(method, q, warmStart, rng, workspace, restricted)
    RealT = real(T)
    pointwiseNorm = _pointwiseNorm(q)
    # The rule terms' norms, for ‖A‖ and for the congruence at every shift,
    # from the norms no parameter changes, each formed once (a coupled
    # port's serves its rule's bound and its couplings').
    norms = _keptRuleNorms(q)
    ruleNorms = _ruleNorms(q, norms)
    normA = _normBound(q, pointwiseNorm, ruleNorms; norms)
    # In the problem's precision: a Float64 target would promote the
    # confirming runs, and the returned vector, of a Float32 problem.
    target = RealT(method.tolerance) * normA
    # Decreases of the shift below this may be rounding: 100ε‖A‖ bounds the
    # error of a Rayleigh quotient computed from products with A.
    resolvable = max(target, _dependenceThreshold(RealT) * normA)
    # With couplings the congruence comes from the factorization of P − σ at
    # every shift; without, from D.
    coupled = method.preconditioner === :diagonal && q.pointwise !== nothing
    pairs = coupled ? _pairEigen(q, workspace) : nothing  # for every shift
    d = (method.preconditioner === :diagonal && q.D !== nothing && !coupled) ?
        q.D.diag : nothing
    # The floor's scale is d_max (with couplings the row-sum bound on
    # ‖D + Ξ‖), or ‖A‖ for a zero diagonal, or 1 for A = 0 (where a zero
    # floor would make M_σ^(−1/2) infinite).
    dMax = d === nothing ? zero(RealT) : _maxAbs(d)
    scale = coupled ? (pointwiseNorm > 0 ? pointwiseNorm :
                       normA > 0 ? normA : one(RealT)) :
            d === nothing ? zero(RealT) :
            dMax > 0 ? dMax : normA > 0 ? normA : one(RealT)
    floor = RealT(method.smallDiagonal) * scale
    factorizationError = 0.0

    # The start: the lowest Ritz vectors of the start block, and the Rayleigh
    # quotient of the first as the first shift.
    start, θ, products = _startBlock(q, method.blockSize, warmStart, rng)
    σ = RealT(first(θ))
    best, bestResidual = start[:, 1:1], RealT(Inf)
    status = :maxIterations
    confirming = false
    # The lower end a confirming run that found nothing below certifies: its
    # shift, or lower by its rounding (the exit test below).
    lowerBound = RealT(-Inf)
    iterations = 0
    # Whether the last run went without its congruence, which could not be
    # held to a quadratic's equalities (`held`), for the result's details.
    refused = false
    while iterations < method.maxIterations
        iterations += 1
        # The run's shift: σ, or for a confirming run σ − resolvable, where
        # Sylvester's law turns "no negative Ritz value" into "no eigenvalue
        # below σ − resolvable" (see the exit test below).
        σRun = confirming ? σ - resolvable : σ
        if coupled
            factor = _factorPointwise(q, σRun, method.pointwise; pairs,
                                      workspace)
            factorizationError = max(factorizationError, factor.backwardError)
            scaling = inv.(sqrt.(max.(abs.(factor.d), floor)))
            q.rules === nothing || _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, factor, scaling, σRun, nothing)
        else
            scaling = d === nothing ? nothing :
                      inv.(sqrt.(max.(abs.(d .- σRun), floor)))
            q.rules === nothing || scaling === nothing ||
                _scaleRuleRows!(scaling, q, ruleNorms)
            F = _Congruence(q, nothing, scaling, σRun, nothing)
        end
        if held !== nothing && scaling !== nothing
            F = _heldCongruence(F, held, workspace)
            refused = F.held === nothing
        end

        θ₁, x̃, Nx̃, ritzVectors, runProducts, normN =
            _lanczosRun(X̃ -> _applyN(F, X̃, workspace), _toTilde(F, start),
                        method, workspace; exhaustive = confirming)
        products += runProducts
        # xᴴ(A − σRun)x = x̃ᴴNx̃ = θ₁, so the Rayleigh quotient of A at x is
        # σRun + θ₁/‖x‖². Outside a confirming run (σRun = σ) it is ≤ σ, since
        # the start block contains the previous x, whose quotient is σ.
        x = _fromTilde(F, x̃)
        x² = sum(abs2, x)
        λNext = σRun + θ₁ / x²
        xNext = x ./ sqrt(x²)
        # (A − σRun)x = F⁻ᴴNx̃, so the residual of A needs no new product.
        residual = norm(_residualMap(F, Nx̃) .+ (σRun - λNext) .* x) / sqrt(x²)
        quotient = λNext
        if residual <= target
            # Confirm with a fresh product, against the Rayleigh quotient of
            # xNext that it gives: the quotient minimizes the residual, and
            # it rounds at the scale of xNext's own product. The shift λNext
            # is the same quotient in exact arithmetic but is computed through
            # the Krylov basis, whose products with A round at ε‖A‖; it steers
            # the iteration and is never reported.
            AxNext = applyA(q, xNext)
            quotient = _rayleighQuotient(xNext, AxNext)
            residual = norm(AxNext .- quotient .* xNext)
            products += 1
        end
        if confirming && λNext >= σRun
            # A run at σ − resolvable, carried to invariance from fresh
            # random directions, found no negative eigenvalue of N (θ₁ ≥ 0):
            # by Sylvester's law no eigenvalue of A lies below σ − resolvable,
            # so σ is λ_min to within resolvable (the tolerance, or what
            # products with A resolve). It has converged if some vector met
            # the residual tolerance; otherwise the tolerance is out of reach.
            # Run at σ itself, the test accepted a decrease of up to
            # resolvable, which a congruence can produce from far above
            # λ_min: warm-started on a higher eigenvector, it returned that
            # eigenvalue as converged.
            # The run's lowest Ritz vector minimizes x̃ᴴNx̃/‖x̃‖², which is
            # xᴴ(A − σRun)x/‖F⁻¹x‖², the quotient of the pencil and not of
            # A: where nothing lies below σRun it can be another eigenvector,
            # one that F⁻¹ stretches (where M_σ is large) while the confirmed
            # one sits where it is small (developer notes §7, "The
            # confirming run's vector"). It replaces the confirmed vector
            # only where its own quotient is as low, to resolvable.
            residual <= target && quotient <= σ + resolvable &&
                ((best, bestResidual) = (xNext, residual))
            status = bestResidual <= target ? :converged : :stagnated
            # The test is exact to the rounding of the run's Ritz values,
            # δ = 100ε‖N‖, and x̃ᴴNx̃ ≥ −δ‖x̃‖² is xᴴ(A − σRun)x ≥ −δ‖F⁻¹x‖²:
            # no eigenvalue of A lies below σRun − δ‖F⁻¹‖². For a congruence
            # of unit range that is the products' rounding, which
            # `resolvable` holds; one of large range (a diagonal entry at
            # the floor under a factored part that is not small there)
            # raises it above, and the lower end is then σ less that
            # rounding (developer notes §7).
            rounding = _dependenceThreshold(RealT) * RealT(normN) *
                       _congruenceNorm(F, RealT)
            lowerBound = min(σRun, σ - rounding)
            break
        end
        # The new vector replaces the best one even when λNext ≥ σ: that is
        # rounding, at which the quotients cannot rank the two vectors, while
        # the new one, from the larger space, usually has the smaller
        # residual (keeping the old one instead stagnated where this
        # converges).
        best, bestResidual = xNext, residual
        # Confirm that the vector is the lowest, with a run from fresh random
        # directions, once it is an eigenpair to the tolerance, or once a run
        # finds no decrease: θ₁ ≥ 0 is impossible in exact arithmetic (the
        # start block contains x, whose pencil quotient is 0), so it means
        # rounding dominates and a restart would only regenerate the same
        # subspace. Otherwise restart from the lowest Ritz vectors at the new
        # shift.
        confirming = residual <= target || λNext >= σ
        start = confirming ?
                hcat(best, _randomBlock(rng, _prototype(q), T, q.n,
                                        method.blockSize)) :
                _fromTilde(F, ritzVectors)
        σ = λNext
    end
    # λ is reported as the Rayleigh quotient of w, from a product with w (for
    # a converged result it repeats the in-loop product), not as the last
    # shift, which rounds at ε‖A‖: on graded subset-sum Lagrangians the shift
    # was off the quotient of its own vector by up to 4e-4 at κ = 0.5 and
    # 3.5e7 at κ = 1, both below ε‖A‖ but far above the rounding of the
    # quotient.
    Aw = applyA(q, best)
    λ = _rayleighQuotient(best, Aw)
    residual = normA > 0 ? Float64(norm(Aw .- λ .* best) / normA) : 0.0
    # A confirmed fixed point whose final residual meets the tolerance has
    # converged. The in-loop test measures the residual through M_σ, whose
    # rounding can stay above a residual the final product resolves (graded
    # problems at tolerances below ε: 1e-26 against a tolerance of 1e-18).
    status === :stagnated && residual <= method.tolerance &&
        (status = :converged)
    bracket, negativeCount, coreRank =
        _lanczosSign(method, q, (lowerBound, λ), pointwiseNorm, normA,
                     workspace)
    # A lower end above λ, a Rayleigh quotient, is refuted by it (a rounding
    # beyond the one allowed for at the confirmation): where no count
    # decided, none is certified then.
    negativeCount === nothing && bracket[1] > bracket[2] &&
        (bracket = (RealT(-Inf), bracket[2]))
    return EigenResult(λ, vec(best), residual, status, iterations,
                       products + 1, negativeCount, factorizationError,
                       coreRank, bracket,
                       refused ? (; preconditioner = :refused) : (;))
end

# The sign of λ_min where Lanczos's bracket (its lower end from the
# confirming run, λ) does not resolve it (developer notes §7): where a
# confirmed bracket meets the window ±singularTolerance·d_max, the
# structured counts of `InertiaCount` decide, one below +window and, if it
# finds eigenvalues, one below −window. The upper end λ is a Rayleigh
# quotient from products, right to their rounding 100ε‖A‖ only (normA is
# the run's ‖A‖), so it meets the window wherever it lies within that
# rounding of it; the lower end, the confirming shift or the run's rounding
# below the converged one, lies `resolvable` (at least that rounding) below
# the converged shift already. Returns the bracket, narrowed by the counts,
# the count of negative eigenvalues below −window (0 when none lies below
# +window) and the core's rank; the bracket as it is and nothing for both
# counts where no count was needed or possible (rule parts, no diagonal, or
# `signCounts = false`).
function _lanczosSign(method::PreconditionedLanczos, q::Quadratic{T},
                      bracket::Tuple, pointwiseNorm::Real, normA::Real,
                      workspace::Workspace)::Tuple where {T}
    RealT = real(T)
    lo, hi = bracket
    window = RealT(method.singularTolerance) * RealT(pointwiseNorm)
    rounding = _dependenceThreshold(RealT) * RealT(normA)
    (method.signCounts && q.rules === nothing && pointwiseNorm > 0 &&
     -Inf < lo < window && hi > -window - rounding) ||
        return bracket, nothing, nothing
    systems = _signSystems(method, q, workspace)
    # The counts certify their side of the window. The ends they leave are
    # the products': the confirming shift below and λ, a Rayleigh quotient,
    # above, each right to a product's rounding only, which in this regime
    # (d_max ≪ ‖A‖) exceeds the window. An end that contradicts a count is
    # that rounding: λ below the lower end, or with no eigenvalue below it,
    # which one count more finds. A bound the counts certify takes its
    # place, −window where they found an eigenvalue below it, and otherwise
    # the direct methods' bound from the structure (`_bracket`). Both ends
    # then hold λ_min to the window. A count that is not certified
    # (developer notes §6, "Certified counts") certifies no end: an upper end
    # that a count does not certify takes the structure's bound, the other
    # ends stay the products' where it would have moved them, and the count
    # of negative eigenvalues is nothing.
    above = _countBelow(systems, window)
    if _noneBelow(above)                             # λ_min ≥ +window
        lo, negativeCount = max(lo, window), 0
        (hi < lo || (isfinite(hi) && !_someBelow(_countBelow(systems, hi)))) &&
            (hi = max(lo, RealT(last(_bracket(systems)))))
    else
        below = _countBelow(systems, -window)
        negativeCount = _certainValue(below)
        if _someBelow(below)                         # λ_min < −window
            (hi < -window && _someBelow(_countBelow(systems, hi))) ||
                (hi = -window)
            lo > hi && (lo = min(hi, RealT(first(_bracket(systems)))))
        elseif _noneBelow(below) && _someBelow(above)   # in the window
            lo, hi = max(lo, -window), min(hi, window)
            lo > hi && ((lo, hi) = (-window, window))
        elseif _noneBelow(below)                     # not below −window
            lo = max(lo, -window)
            hi < lo && (hi = max(lo, RealT(last(_bracket(systems)))))
        elseif _someBelow(above)                     # below +window
            hi = min(hi, window)
            lo > hi && (lo = min(hi, RealT(first(_bracket(systems)))))
        end
    end
    return (lo, hi), negativeCount, systems.coreRank[]
end

# The structured counts that decide the sign below the products' resolution:
# `InertiaCount`'s shifted systems at the run's tolerance and factorization.
function _signSystems(method::PreconditionedLanczos, q::Quadratic,
                      workspace::Workspace)::_ShiftedSystems
    counter = InertiaCount(real(eltype(q));
                           singularTolerance = method.singularTolerance,
                           pointwise = method.pointwise,
                           smallPivot = method.smallPivot)
    return _ShiftedSystems(q, counter, _subWorkspace(workspace, :sign))
end

# =============================================================================
# Helpers of preconditioned Lanczos
# =============================================================================

# The start: an orthonormal block of `blockSize` columns (at most n), the
# warm start when given, filled up with random vectors orthogonal to it,
# rotated to its Ritz vectors by Rayleigh–Ritz (a larger warm start is
# reduced to its lowest `blockSize` Ritz vectors). Returns the Ritz vectors,
# their Ritz values and the number of products taken.
function _startBlock(q::Quadratic{T}, blockSize, warmStart,
                     rng)::Tuple{AbstractMatrix, AbstractVector, Int} where {T}
    proto = _prototype(q)
    target = min(blockSize, q.n)
    X = warmStart === nothing ? _zerosLike(proto, T, q.n, 0) :
        _orthonormalize(_copyAs(T, _asMatrix(warmStart)))
    X = _randomFill(X, rng, proto, T, q.n, target)
    θ, Y = _rayleighRitz(X, applyA(q, X))
    keep = min(target, size(Y, 2))
    return multiply(X, _onDeviceOf(X, Y[:, 1:keep])), θ[1:keep], size(X, 2)
end

# The orthonormal block X (n × k) filled up to `target` columns with random
# vectors from `rng`, each fill projected out of X and orthonormalized: the
# end of every start (`_startBlock`; the Davidson methods' `_davidsonStart`
# and `_shiftInvertStart`, src/rules/). A fill loses the columns that fail
# the dependence test, so five attempts, a guard: one filled every block
# measured in Float64 and ComplexF64; in Float32 a block that fills the
# space took a second about once in 300 of Lanczos's fills and none a third
# (developer notes §9, 2026-12-12), and a fill of the whole space of 200 a
# second in 885 of 1000 of the Davidson methods' starts and a third in one
# (§11).
function _randomFill(X::AbstractMatrix, rng, proto, ::Type{T}, n::Integer,
                     target::Integer)::AbstractMatrix where {T}
    for attempt in 1:5
        size(X, 2) >= target && break
        X = hcat(X, _orthonormalize(_projectOut(
            _randomBlock(rng, proto, T, n, target - size(X, 2)), X)))
    end
    return X
end

# Project the columns of V out of the span of the orthonormal block X
# (twice).
function _projectOut(V, X)::AbstractMatrix
    for pass in 1:2
        V = V .- multiply(X, multiply(X', V))
    end
    return V
end

# The congruence F of a Lanczos run at the shift σ (σRun above): x = F x̃ and
# N = Fᴴ(A − σ)F, with the residual mapped back by (A − σ)x = F⁻ᴴNx̃. Without
# couplings F = M^(−1/2) is a diagonal, `scaling` (nothing for M = I), so
# Fᴴ = F and F⁻ᴴ = F⁻¹. With couplings F = T⁻ᴴ max(|D_T|, floor)^(−1/2) from
# the factorization P − σ = T D_T Tᴴ, `scaling` being that inverse square
# root.
_scaled(::Nothing, X)::AbstractVecOrMat = X
_scaled(s, X)::AbstractVecOrMat = s .* X
_unscaled(::Nothing, X)::AbstractVecOrMat = X
_unscaled(s, X)::AbstractVecOrMat = X ./ s

# x = F x̃, x̃ = F⁻¹x, and F⁻ᴴ.
_fromTilde(F::_Congruence, X̃)::AbstractMatrix =
    F.factor === nothing ? _scaled(F.scaling, X̃) :
    _applyTInverseAdjoint(F.factor, F.q, F.scaling .* X̃)
_toTilde(F::_Congruence, X)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, X) :
    _applyTAdjoint(F.factor, F.q, X) ./ F.scaling
_residualMap(F::_Congruence, Ỹ)::AbstractMatrix =
    F.factor === nothing ? _unscaled(F.scaling, Ỹ) :
    _applyT(F.factor, F.q, Ỹ ./ F.scaling)

# ‖F⁻¹‖², which turns a bound on N into one on A − σ (xᴴ(A − σ)x = x̃ᴴNx̃
# with x̃ = F⁻¹x): 1 for M = I, the largest entry of M = scaling⁻² without
# couplings, and with them the norm of F⁻ᴴF⁻¹ = T max(|D_T|, floor) Tᴴ, 1.1
# times a power estimate from `iterations` applications from a start of its
# own (the run's random numbers are not drawn on).
function _congruenceNorm(F::_Congruence, ::Type{RealT};
                         iterations::Integer = 20)::RealT where {RealT}
    F.scaling === nothing && return one(RealT)
    F.factor === nothing && return RealT(inv(minimum(F.scaling))^2)
    v = _randomBlock(Xoshiro(0), _prototype(F.q), eltype(F.q), F.q.n, 1)
    estimate = zero(RealT)
    for iteration in 1:iterations
        v = _residualMap(F, _toTilde(F, v ./ norm(v)))
        estimate = RealT(norm(v))
    end
    return RealT(1.1) * estimate
end

# The congruence held to the directions of the equalities of `restricted`
# (developer notes §7, "Lanczos's congruence held"), for a run on its
# restricted quadratic: x = F x̃ is a direction exactly where x̃ is
# orthogonal to Fᴴ times the equalities' columns, the scaled span, whose
# orthonormal basis F̂ the congruence then keeps, so that the run's operator
# is
#
#     Ñ = P̃ Fᴴ(A − σ)F P̃ + F̂F̂ᴴ,    P̃ = I − F̂F̂ᴴ,
#
# N on the scaled directions and 1 on the scaled span (`_applyN`). It is a
# congruence of the restricted operator still: for x a direction,
# xᴴ(A − σ)x = x̃ᴴÑx̃ with x̃ = F⁻¹x, and the span adds positive values
# alone, so that Sylvester's law and the exit test read as they do, with
# ‖Ñ‖ for ‖N‖. Scaled columns that are dependent to rounding have no such
# basis: the run then goes without a congruence, on the restricted
# operator itself. (`base` has a scaling; without one there is nothing to
# hold.)
function _heldCongruence(base::_Congruence, restricted::_Restricted,
                         workspace::Workspace)::_Congruence
    scaled = _congruenceAdjoint(base, restricted.F, workspace)
    basis = _orthonormalColumns(scaled)
    (basis === nothing || size(basis, 2) < size(scaled, 2)) &&
        return _Congruence(base.q, nothing, nothing, base.σ, nothing)
    return _Congruence(base.q, base.factor, base.scaling, base.σ, basis)
end

# Fᴴ Y for the congruence x = F x̃: the scaling's rows, after T⁻¹ with
# couplings (x = T⁻ᴴ(s .* x̃)).
function _congruenceAdjoint(F::_Congruence, Y::AbstractMatrix,
                            workspace::Workspace)::AbstractMatrix
    F.factor === nothing && return _scaled(F.scaling, Y)
    inner = _transform!(similar(Y, _transformEltype(F.factor, Y), size(Y)...),
                        F.factor, F.q.pointwise, Y, :inverse, workspace)
    return F.scaling .* inner
end

# N X̃ = Fᴴ(A − σ)F X̃ (one product with A per column). The intermediate blocks
# live in the workspace; the result is new, as it joins the basis's image NV.
# Held to the directions of a quadratic's equalities (`_heldCongruence`),
# ÑX̃: the scaled span taken off the block, the product, the span taken off
# again, and what was taken off first put back, five thin products more.
function _applyN(F::_Congruence, X̃, workspace::Workspace)::AbstractMatrix
    F.held === nothing && return _applyCongruence(F, X̃, workspace)
    F̂ = F.held
    onSpan = multiply(F̂', X̃)
    inner = _scratch(workspace, :lanczosHeld, X̃,
                     promote_type(eltype(F̂), eltype(X̃)), size(X̃)...)
    inner .= X̃
    multiply!(inner, F̂, onSpan, -1, true)
    NX = _applyCongruence(F, inner, workspace)
    multiply!(NX, F̂, multiply(F̂', NX), -1, true)
    return multiply!(NX, F̂, onSpan, true, true)
end

function _applyCongruence(F::_Congruence, X̃,
                          workspace::Workspace)::AbstractMatrix
    if F.factor === nothing
        X = F.scaling === nothing ? X̃ :
            (_scratch(workspace, :lanczosX, X̃,
                      promote_type(eltype(F.scaling), eltype(X̃)),
                      size(X̃)...) .= F.scaling .* X̃)
    else
        scaled = _scratch(workspace, :lanczosScaled, X̃,
                          promote_type(eltype(F.scaling), eltype(X̃)),
                          size(X̃)...)
        scaled .= F.scaling .* X̃
        X = _transform!(_scratch(workspace, :lanczosX, X̃,
                                 _transformEltype(F.factor, scaled),
                                 size(X̃)...),
                        F.factor, F.q.pointwise, scaled, :inverseAdjoint,
                        workspace)
    end
    AX = applyA!(_scratch(workspace, :lanczosProduct, X,
                          promote_type(eltype(F.q), eltype(X)), size(X)...),
                 F.q, X)
    F.factor === nothing || return _shiftedInFactorBasis(F, AX, X, workspace)
    return F.scaling === nothing ? AX .- F.σ .* X :
           F.scaling .* (AX .- F.σ .* X)
end

# F.scaling .* T⁻¹(AX − σX), the coupled case of `_applyN`.
function _shiftedInFactorBasis(F::_Congruence, AX, X,
                               workspace::Workspace)::AbstractMatrix
    shifted = _scratch(workspace, :lanczosShifted, AX,
                       promote_type(eltype(AX), typeof(F.σ), eltype(X)),
                       size(AX)...)
    shifted .= AX .- F.σ .* X
    Z = _transform!(_scratch(workspace, :lanczosFactorBasis, AX,
                             _transformEltype(F.factor, shifted),
                             size(AX)...),
                    F.factor, F.q.pointwise, shifted, :inverse, workspace)
    return F.scaling .* Z
end

# One run of block Lanczos with full reorthogonalization on the Hermitian
# operator `applyN`, from the block X̃₀: the basis V, its image NV and the
# projected matrix VᴴNV are extended block by block. The run ends when the
# lowest Ritz pair has converged (‖Nx̃ − θx̃‖ ≤ innerTolerance·|θ|, or to the
# rounding level), when the Krylov space is invariant (the next block
# vanishes to the rounding level), or at krylovDimension; with `exhaustive`,
# only the last two end it. Returns the lowest Ritz pair (θ, x̃, Nx̃), the
# lowest blockSize Ritz vectors, the number of products, and the largest
# magnitude of the Ritz values, ‖N‖ on the run's space. V and NV grow in
# workspace buffers, exactly as `hcat` would form them.
function _lanczosRun(applyN, X̃₀, method::PreconditionedLanczos,
                     workspace::Workspace = Workspace(); exhaustive::Bool
                     )::Tuple{Real, AbstractMatrix, AbstractMatrix,
                              AbstractMatrix, Int, Real}
    RealT = real(eltype(X̃₀))
    V = _orthonormalize(X̃₀)
    NV = applyN(V)
    products = size(V, 2)
    projected = Array(multiply(V', NV))
    projected = (projected + projected') / 2
    newest = NV
    while true
        values, G = hermitianEigen(projected)    # Ritz values, coefficients
        θ₁ = values[1]
        # The rounding level, relative to ‖N‖.
        rounding = _dependenceThreshold(RealT) * maximum(abs, values)
        full = size(V, 2) + method.blockSize > method.krylovDimension
        # The lowest Ritz pair and its convergence, which only a run that is
        # not exhaustive reads before it returns: an exhaustive (confirming)
        # run, the longest, forms the pair once, at its return.
        x̃ = Nx̃ = nothing
        converged = false
        if !exhaustive || full
            x̃, Nx̃ = _lowestRitzPair(V, NV, G)
            converged = norm(Nx̃ .- θ₁ .* x̃) <=
                        max(method.innerTolerance * abs(θ₁), rounding)
        end
        # The next block: N times the newest block, orthogonal to the basis;
        # columns that vanish to the rounding level mean an invariant
        # subspace. Its normalization scales up the small difference of
        # nearly parallel columns, and with it what the projection left
        # along the basis, so the block is projected again while it overlaps
        # the basis (`_reprojected`): a run that goes on from a block which
        # overlaps it by 10⁻¹¹ has a singular basis two blocks later, and
        # Ritz values that are none (developer notes §7, "The run's blocks,
        # against the basis").
        next = nothing
        if !full && (exhaustive || !converged)
            next = _projectOut(newest, V)
            alive = findall(>(rounding), _columnNorms(next))
            next = isempty(alive) ? nothing :
                   _reprojected(V, _orthonormalize(next[:, alive]))
            next !== nothing && size(next, 2) == 0 && (next = nothing)
        end
        if next === nothing
            x̃ === nothing && ((x̃, Nx̃) = _lowestRitzPair(V, NV, G))
            keep = min(method.blockSize, size(G, 2))
            ritzVectors = multiply(V, _onDeviceOf(V, G[:, 1:keep]))
            return θ₁, x̃, Nx̃, ritzVectors, products, maximum(abs, values)
        end
        Nnext = applyN(next)
        products += size(next, 2)
        VᴴNnext = Array(multiply(V', Nnext))
        nextᴴNnext = Array(multiply(next', Nnext))
        projected = [projected VᴴNnext;
                     VᴴNnext' (nextᴴNnext + nextᴴNnext') / 2]
        V = _appendColumns(workspace, :krylovBasis, V, next;
                           capacity = method.krylovDimension)
        NV = _appendColumns(workspace, :krylovImage, NV, Nnext;
                            capacity = method.krylovDimension)
        newest = Nnext
    end
end

# The lowest Ritz vector x̃ = Vg and its image Nx̃ = NVg, g the first column
# of the Ritz coefficients G.
function _lowestRitzPair(V::AbstractMatrix, NV::AbstractMatrix,
                         G::AbstractMatrix)::Tuple
    g = _onDeviceOf(V, G[:, 1:1])
    return multiply(V, g), multiply(NV, g)
end

# [V next] as `hcat` forms it (the promoted element type, the same values),
# as a view of a workspace buffer that `role` keeps per element type and
# grows by doubling, to `capacity` columns at most where that holds [V next]
# (a run's Krylov dimension, which its basis never exceeds): V is the run's
# first block, which is copied in, or already a view of that buffer. Its
# columns are contiguous, so products read the view as they would the
# matrix.
function _appendColumns(workspace::Workspace, role, V::AbstractMatrix,
                        next::AbstractMatrix;
                        capacity::Integer = typemax(Int))::AbstractMatrix
    T = promote_type(eltype(V), eltype(next))
    n, k, b = size(V, 1), size(V, 2), size(next, 2)
    key = (role, T, typeof(_storage(next)).name.wrapper)
    buffer = get(workspace.arrays, key, nothing)
    inBuffer = buffer !== nothing && V isa SubArray && parent(V) === buffer
    if buffer === nothing || size(buffer, 1) != n || size(buffer, 2) < k + b
        doubled = 2 * (buffer === nothing ? 0 : size(buffer, 2))
        columns = max(k + b, min(doubled, capacity))
        grown = similar(_storage(next), T, n, columns)
        copyto!(view(grown, :, 1:k), V)
        workspace.arrays[key] = buffer = grown
    elseif !inBuffer
        copyto!(view(buffer, :, 1:k), V)
    end
    copyto!(view(buffer, :, k+1:k+b), next)
    return view(buffer, :, 1:k+b)
end
