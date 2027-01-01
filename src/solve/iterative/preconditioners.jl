# Conjugate gradients' set-up and preconditioners (developer notes §7): what
# the right-hand sides share (‖A‖, the preconditioner, the deflation space),
# the preconditioner that keeps columns of the factored part, and the
# preconditioner applied.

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
# (`_withKeptColumns`); otherwise, and where it is refused, the pointwise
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
               _withKeptColumns(method, bare, kept, q, held, workspace)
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
function _withKeptColumns(method::ConjugateGradient, bare::_CGSetup,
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
# core values on the host. `dMax` is the compression's d_max where a
# caller has its own (`_noneStiff`), and otherwise the diagonal's largest
# entry, or `normA` without one.
function _groupwiseCompressed(q::Quadratic{T}, groups::AbstractVector,
                              coreTolerance::Real, normA::Real;
                              dMax::Union{Nothing, Real} = nothing
                              )::Vector{NamedTuple} where {T}
    RealT = real(T)
    pieces = NamedTuple[]
    isempty(groups) && return pieces
    d = q.D === nothing ? _zerosLike(_prototype(q), RealT, q.n) : q.D.diag
    largest = _maxAbs(d)
    dMax === nothing && (dMax = largest > 0 ? largest : RealT(normA))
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

# The |D| preconditioner as the vector of its inverse entries, or nothing.
# With couplings these are the inverse entries of |D_T| from the
# factorization P = T D_T Tᴴ at σ = 0, the preconditioner being
# T⁻ᴴ|D_T|⁻¹T⁻¹.
function _diagonalPreconditioner(q::Quadratic, kind::Symbol, normA,
                                 factor = nothing
                                 )::Union{Nothing, AbstractVector}
    (kind === :none || iszero(normA)) && return nothing
    if factor === nothing
        q.D === nothing && return nothing
        magnitudes = abs.(q.D.diag)
    else
        magnitudes = abs.(factor.d)
    end
    return ifelse.(iszero.(magnitudes), inv(normA), inv.(magnitudes))
end
