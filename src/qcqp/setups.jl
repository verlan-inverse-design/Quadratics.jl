# What a caller keeps of an evaluation slot's solves and checks from one
# call to the next (`SolveSetup`; developer notes §10): the setup of a
# direct solve and of its certificates' refinement, the kept set-up of
# conjugate gradients and its Gram matrix, the wall's span, the quadratic
# that the slot's solves run on with its projector and restricted
# quadratic, and what a direct check starts from.

# The setup of a direct solve with `method` of the evaluation slot's
# quadratic, by the slot's block plan, with the wall's span `wall` eliminated
# where one is named (checked, `_slotWall`): the one that the caller holds
# of the slot's solve (`setup`; `_keptSetup`), when the options it factors
# and partitions with are the same (the status counts aside) and so is the
# span (`_sameSpan`), and otherwise a new one in the workspace, without the
# counts of the status (with the span, on S by the slot's projector where
# the slot is held to equalities).
#
# The merged solve's setup (`DirectSolve`'s `merged`) is of the slot's
# quadratic as it is assembled, with no solved form (`_mergedSlotSetup`);
# what it declines has the bordered systems' (`_borderedSlotSetup`).
function _slotSetup(L::Lagrangian, s::_EvalSlot, method::DirectSolve,
                    workspace::Workspace,
                    wall::Union{Nothing, AbstractMatrix} = nothing,
                    setup::Union{Nothing, SolveSetup} = nothing
                    )::Union{_DirectSetup, _ChunkedSetup, _WallSetup,
                             _MergedSetup}
    merged = _mergedSlotSetup(s, method, wall, setup)
    merged === nothing || return merged
    return _borderedSlotSetup(L, s, method, workspace, wall, setup)
end

# The bordered systems' setup of a direct solve of the slot, on its solved
# form: the caller's where it serves, or a new one (`_slotSetup`).
function _borderedSlotSetup(L::Lagrangian, s::_EvalSlot, method::DirectSolve,
                            workspace::Workspace,
                            wall::Union{Nothing, AbstractMatrix} = nothing,
                            setup::Union{Nothing, SolveSetup} = nothing
                            )::Union{_DirectSetup, _ChunkedSetup, _WallSetup}
    method = _withoutMerged(method)
    kept = _keptSetup(s, setup)
    kept isa Union{_DirectSetup, _ChunkedSetup, _WallSetup} &&
        _sameSetup(_setupMethod(kept), method) &&
        _sameSpan(kept, wall) && return kept
    q = _structural(L, s, setup)
    wall === nothing ||
        return _wallSetup(_withoutStatusCounts(method), q, wall, workspace,
                          s.blockPlan; projector = _slotProjector(L, s),
                          given = s.quadratic)
    return _directSetup(_withoutStatusCounts(method), q, workspace,
                        s.blockPlan; keptGram = _keptGram!(setup, s))
end

# The setup of conjugate gradients with the wall's span `wall` (checked,
# `_slotWall`) eliminated, of the slot's quadratic: the one that the caller
# holds of the slot's solve (`setup`), where that was made with the same
# span by a method of the same options and to a tolerance at least as tight
# (`_sameSetup`), and otherwise a new one in the workspace, on S by the
# slot's projector where the slot is held to equalities.
function _slotSetup(L::Lagrangian, s::_EvalSlot, method::ConjugateGradient,
                    workspace::Workspace, wall::AbstractMatrix,
                    setup::Union{Nothing, SolveSetup} = nothing)::_WallSetup
    kept = _keptSetup(s, setup)
    kept isa _WallSetup && _sameSetup(_setupMethod(kept), method) &&
        _sameSpan(kept, wall) && return kept
    q = _structural(L, s, setup)
    return _wallSetup(method, q, wall, workspace,
                      isMixed(q) ? nothing : s.blockPlan;
                      projector = _slotProjector(L, s),
                      gram = _keptGram!(setup, s), given = s.quadratic)
end

# The setup with the wall's span that the caller holds of the slot's solve
# (`setup`), for the solves of its certificates' refinement by conjugate
# gradients with that span (`wall`, checked; `_refinedBounds`), which run
# on the host: that setup where the slot's arrays are the host's, its
# quadratic is not mixed (a mixed slot's setup is its realification's), and
# the setup serves the method and the span as it would the slot's own
# solves (`_slotSetup`). Nothing otherwise: the refinement's solves then
# make their own.
function _refinementSetup(s::_EvalSlot, method, wall,
                          setup::Union{Nothing, SolveSetup}
                          )::Union{Nothing, _WallSetup}
    (method isa ConjugateGradient && wall !== nothing &&
     !isMixed(s.quadratic) && s.x isa Array) || return nothing
    kept = _keptSetup(s, setup)
    return kept isa _WallSetup{<:_ComplementProducts} &&
           _sameSetup(_setupMethod(kept), method) &&
           _sameSpan(kept, wall) ? kept : nothing
end

# The merged solve's setup of the slot's quadratic as it is assembled, with
# the wall's span `wall` eliminated where one is named: the one that the
# caller holds of the slot's solve where it serves (the same options, the
# status counts aside, and the same span), and otherwise a new one, without
# the counts of the status, from what the caller's `SolveSetup` keeps of the
# columns' factor from point to point: also where the caller holds a merged
# setup that does not serve (other options, another span), or the set-up of
# a method by products. Nothing for another method, on a block plan's
# chunks, where the caller holds a direct setup of the bordered systems for
# the slot as it is (the merged solve declined the slot at its solve, or
# the caller solved without the option: the bordered systems go on from
# theirs), and where the merged solve declines.
function _mergedSlotSetup(s::_EvalSlot, method,
                          wall::Union{Nothing, AbstractMatrix} = nothing,
                          setup::Union{Nothing, SolveSetup} = nothing
                          )::Union{Nothing, _MergedSetup}
    _takesMerged(method, s) || return nothing
    kept = _keptSetup(s, setup)
    if kept isa _MergedSetup
        _sameSetup(_setupMethod(kept), method) && _sameSpan(kept, wall) &&
            return kept
    elseif kept !== nothing && _setupMethod(kept) isa DirectSolve
        return nothing
    end
    made = _mergedSetup(_withoutStatusCounts(method), s.quadratic; wall,
                        held = setup === nothing ? nothing : setup.factor)
    return made isa _MergedSetup ? made : nothing
end

# The set-up of conjugate gradients on the columns' complement for the
# slot's quadratic as it is assembled, as `_mergedSlotSetup` has the merged
# solve's: the one that the caller holds of the slot's solve, where it was
# made by a method of the same options (`_sharesCGSetup`, and the limit of
# the columns; the rounds and what a run may leave are the solves' alone)
# with the same span, and with the same directions to deflate or for a call
# that names none (they change what the iteration takes, not what it
# converges to); otherwise a new one in the workspace, on the columns'
# factor that the caller keeps.
# Nothing where the form declines, and where the caller holds a set-up of
# conjugate gradients' other mechanisms for the slot as it is.
function _complementSlotSetup(s::_EvalSlot, method::ConjugateGradient,
                              wall::Union{Nothing, AbstractMatrix},
                              deflation, workspace::Workspace,
                              setup::Union{Nothing, SolveSetup}
                              )::Union{Nothing, _ComplementSetup}
    kept = _keptSetup(s, setup)
    if kept isa _ComplementSetup
        _sharesCGSetup(kept.method, method) &&
            kept.method.complementColumns == method.complementColumns &&
            _sameSpan(kept, wall) &&
            (deflation === nothing ||
             _sameDirections(kept.deflation, _asMatrix(deflation))) &&
            return kept
    elseif kept !== nothing && _setupMethod(kept) isa ConjugateGradient
        return nothing
    end
    _checkRules(s.quadratic, "solve!")
    made = _complementSetup(
        method, s.quadratic, _subWorkspace(workspace, :complement); wall,
        deflation = _checkDeflation(s.quadratic, deflation, "solve!"),
        held = setup === nothing ? nothing : setup.factor)
    return made isa _ComplementSetup ? made : nothing
end

# Whether a method is conjugate gradients on the columns' complement.
_takesComplement(method)::Bool =
    method isa ConjugateGradient && method.complement

# Whether a slot's solve by `method` is the merged solve's to try: its
# option, off a block plan's chunks, and within the range that the direct
# methods hold unscaled (`_rangeExponent`): beyond it the bordered systems
# refuse a slot, whose setup is kept, by name, and the merged solve leaves
# them to.
_takesMerged(method, s::_EvalSlot)::Bool =
    _isMerged(method) && !_isChunked(s.blockPlan) &&
    _rangeExponent(s.quadratic; light = false) === nothing

# The setup that a caller's `SolveSetup` holds of the slot as it is
# assembled now: one made by a solve of this slot (of its solved form,
# `_structural`, or by the merged solve of its quadratic) that no assembly
# has followed. Nothing otherwise, and without a `SolveSetup`.
function _keptSetup(s::_EvalSlot, setup::Union{Nothing, SolveSetup}
                    )::Union{Nothing, _DirectSetup, _ChunkedSetup,
                             _WallSetup, _CGKept, _MergedSetup,
                             _ComplementSetup}
    setup === nothing && return nothing
    return _isSetupOf(setup, s) ? setup.setup : nothing
end

# What conjugate gradients' solves of a slot without a span share of their
# set-up (`_CGKept`, src/solve/iterative/kept.jl), new, in the caller's
# `SolveSetup`, with the Gram matrix that it keeps from one assembly to the
# next (`_keptGram!`): nothing without one.
_newKept(method::ConjugateGradient, setup::SolveSetup,
         s::_EvalSlot)::_CGKept =
    _cgKept(method, setup.workspace, _keptGram!(setup, s))
_newKept(method, setup, s::_EvalSlot)::Nothing = nothing

# That set-up as the caller holds it of the slot's solve (`setup`), where
# it serves a solve by `method`: the slot assembled as at that solve, and
# the method's options those it was made for (`_servesCG`). Nothing
# otherwise.
function _servingKept(s::_EvalSlot, setup::Union{Nothing, SolveSetup},
                      method)::Union{Nothing, _CGKept}
    kept = _keptSetup(s, setup)
    return _servesCG(kept, method) ? kept : nothing
end

# What a solve of the slot made (`made`: a setup, or nothing for a solve
# that keeps none), into the caller's `SolveSetup`, marked as the slot's as
# it is assembled now.
function _keepSetup!(setup::SolveSetup, s::_EvalSlot, made)::SolveSetup
    setup.setup = made
    setup.quadratic = _isOfGiven(made) ? s.quadratic : _structural(s)
    setup.assembly = s.assembly
    return setup
end

# The caller's `SolveSetup` of the slot as it is assembled now among those
# given (`setups`, entries that are nothing skipped), or nothing: for the
# operations on every solved slot (the recombinations' refinement,
# src/qcqp/walls.jl).
function _setupOf(s::_EvalSlot, setups)::Union{Nothing, SolveSetup}
    for setup in setups
        setup === nothing && continue
        _isSetupOf(setup, s) && return setup
    end
    return nothing
end

# Whether a caller's `SolveSetup` was filled by a solve of the slot as it is
# assembled now: the setup's quadratic is the slot's solved form, which that
# solve formed, or the slot's quadratic itself (`_isOfGiven`), and no
# assembly has followed.
_isSetupOf(setup::SolveSetup, s::_EvalSlot)::Bool =
    setup.assembly == s.assembly && setup.quadratic !== nothing &&
    setup.quadratic === (_isOfGiven(setup.setup) ? s.quadratic : s.solved)

# Whether a setup is made of the slot's quadratic as it is assembled, which
# has no solved form then: the merged solve's, and that of conjugate
# gradients on the columns' complement.
_isOfGiven(setup)::Bool = setup isa Union{_MergedSetup, _ComplementSetup}

# The wall's span that a `SolveSetup`'s solve took, as its columns were
# named, or nothing: the default span of the operations given the setup
# (`wallSpan`).
_setupSpan(setup::SolveSetup)::Union{Nothing, AbstractMatrix} =
    _setupSpan(setup.setup)

# The wall's span that a direct method, conjugate gradients or the check
# on the wall's complement (`WallComplement`) takes on evaluation slot
# `evalSlot` (the keyword `wall` of the slot's solves and checks), checked
# as a quadratic's (`_checkWall`): nothing without one, and for the other
# methods, which ignore it. On a slot whose quadratic has
# rule parts the methods by products take it, and of the direct methods
# the merged solve; the bordered systems refuse it by name (developer notes
# §6, "The span's part in the working precision"; `_checkSpanRules`). A
# slot held to equalities takes the span on S ("The span on
# S"). A mixed slot's span is on its rows, the realified ones, as its
# vectors are, and goes to its realification, which the slot's solves run
# on.
function _slotWall(L::Lagrangian, evalSlot::Integer, method, wall,
                   operation::String)::Union{Nothing, AbstractMatrix}
    (wall === nothing || !_takesWall(method)) && return nothing
    q = _evalSlot(L, evalSlot).quadratic
    return _checkWall(q, wall, operation, method)
end

"""
    holdsBasis(setup)

Whether a [`SolveSetup`](@ref) carries the basis of some factor group's
columns, as it does once one of them was in the span of others, or near it, at
a point it served (developer notes §6, "The columns' basis"). It serves later
points while it costs them few times the rounding of a basis of their own; a
program that wants a point's own, before steps that ask for the last digits,
solves the point with a new `SolveSetup`.
"""
holdsBasis(setup::SolveSetup)::Bool = any(!isempty, setup.bases)

# The quadratic an evaluation slot's solves, checks and setups run on: its
# assembled quadratic's solved form (`_solvedForm`, src/solve/interface.jl),
# made at the first of them after an assembly and kept with the slot until it
# is assembled again or its quadratic is reset (`assemble!`, `_invalidate!`).
# With the caller's `SolveSetup` its columns' bases are those that it holds,
# where they serve, and are left there for the next assembly. Where it holds
# none (its columns were apart, or are not known yet) the Gram matrix of the
# groups as assembled is formed first, or taken from the `SolveSetup`: where
# nothing is folded it is the solved form's too (`_keptGram!`).
_structural(s::_EvalSlot)::Quadratic =
    s.solved === nothing ? _solvedForm!(s, nothing) : s.solved
function _structural(L::Lagrangian, s::_EvalSlot,
                     setup::Union{Nothing, SolveSetup})::Quadratic
    s.solved === nothing || return s.solved
    if setup !== nothing && setup.projector !== L.projector
        foreach(empty!, setup.bases)         # held beside other equalities
        setup.projector = L.projector
    end
    return _solvedForm!(s, setup)
end
function _solvedForm!(s::_EvalSlot, setup::Union{Nothing, SolveSetup}
                      )::Quadratic
    q = s.quadratic
    bases = setup === nothing ? (nothing, nothing) : setup.bases
    own = !isMixed(q) && (setup === nothing || isempty(first(bases)))
    kept = own ? _groupsGram!(setup, q, s.blockPlan) :
           setup === nothing ? nothing : setup.keptGram
    s.solved = _solvedForm(q, bases; kept)
    s.gram = own && s.solved === q ? kept : nothing
    return s.solved
end

# The projector of the equalities of that quadratic: the Lagrangian's, its
# objective's, whose equality groups every slot's quadratic copies in their
# order (so it is the one the slot's would give, bit for bit); for a mixed
# slot, that of its realification, formed here (the Lagrangian's is the
# objective's realification's, the same columns).
_slotProjector(L::Lagrangian, s::_EvalSlot
               )::Union{Nothing, EqualityProjector} =
    isMixed(s.quadratic) ? _equalityProjector(_structural(s)) : L.projector

# The restricted quadratic of a slot held to equalities, for a method that
# holds them through it (conjugate gradients and the Lanczos checks, the
# check on the wall's complement through its inner check; developer notes
# §7, "Equalities by products"): formed with the slot's
# projector (`_slotProjector`) at the first such call after an assembly,
# and kept with the slot until it is assembled again or its quadratic is
# reset (`assemble!`, `_invalidate!`), so that the slot's solves, checks
# and solves for a caller's right-hand sides share it; their results are
# those of one formed for each (with rule parts too, which the restricted
# quadratic keeps). Nothing without equalities and for another method; and
# for the shift-and-invert Davidson without rule parts, which holds the
# equalities in its shifted systems.
function _slotRestricted(L::Lagrangian, s::_EvalSlot,
                         method)::Union{Nothing, _Restricted}
    method isa Union{ConjugateGradient, PreconditionedLanczos, SplitLanczos,
                     CarriedSplit, WallComplement, ShiftInvertDavidson} ||
        return nothing
    q = _structural(s)
    _hasEqualities(q) || return nothing
    (method isa ShiftInvertDavidson && q.rules === nothing) && return nothing
    s.restricted === nothing &&
        (s.restricted = _restricted(q, _slotProjector(L, s)))
    return s.restricted
end

# The columns from which a caller's `SolveSetup` keeps a slot's factor
# groups' Gram matrix across its setups (`_keptGram!`). Comparing the
# groups with the copies reads every entry of U twice, which at 32 columns
# costs from half as much as forming the Gram matrix and its eigenvalue
# again to as much, and at 64 from a third to a half (on the host, n = 10⁴
# to 10⁵; developer notes §9); below, the copies would double the factor's
# memory for nothing.
const _KEPT_GRAM_COLUMNS = 64

# The Gram matrix of the slot's factor groups, of its solved form
# (`_KeptGram`), for a setup of that quadratic, a direct method's
# (`_compress`'s `keptGram`) or conjugate gradients' (their bound on ‖A‖ and
# their search for stiff columns, `_stiffHeld`), and for its norm bound:
# formed at the first call after an assembly and kept with the slot until
# the next. Nothing where a setup forms none (`_groupsGram`).
function _keptGram!(setup::Union{Nothing, SolveSetup},
                    s::_EvalSlot)::Union{Nothing, _KeptGram}
    q = _structural(s)
    s.gram === nothing && (s.gram = _groupsGram!(setup, q, s.blockPlan))
    return s.gram
end

# `_groupsGram` of a slot's quadratic q with what the caller's `SolveSetup`
# keeps from one assembly to the next (`setup`; nothing without one, and
# from `_KEPT_GRAM_COLUMNS` columns): the Gram matrix and the factored term
# that it keeps, while the groups' columns, on the same rows, and cores are
# bit for bit those they were formed from; the Gram matrix alone, the term to
# be formed again, where only cores moved (a family's factor, which its
# multiplier scales); both formed anew otherwise. They are formed by the
# calls that a setup without them makes, so that its results are those of a
# fresh setup bit for bit, and are checked against the groups at every
# assembly, so that nothing that writes the groups (an assembly, a
# representative's update, a fold, a write into the Lagrangian's objective, a
# solve of another slot with the same `SolveSetup`) needs to drop them. The
# one returned has q's own arrays: another slot's assembly writes the
# `SolveSetup`'s copies while this slot's point stands.
function _groupsGram!(setup::Union{Nothing, SolveSetup}, q::Quadratic{T},
                      plan::BlockPlan)::Union{Nothing, _KeptGram} where {T}
    (setup !== nothing && _sharesGram(q) && !_isChunked(plan) &&
     _rank(q.lowRank) >= _KEPT_GRAM_COLUMNS) || return _groupsGram(q, plan)
    groups, kept = q.lowRank, setup.keptGram
    if kept !== nothing && _sameColumns(kept, q, eachindex(groups))
        if !all(isequal(group.C, C) for (group, C) in zip(groups, kept.C))
            foreach(copyto!, kept.C, (group.C for group in groups))
            kept = _KeptGram(kept.layout, kept.supports, kept.columns, kept.U,
                             kept.held, kept.C, kept.gram,
                             Ref{Union{Nothing, real(T)}}(nothing))
            setup.keptGram = kept
        end
        return _ofGroups(q, kept.gram, kept.factored)
    end
    formed = _groupsGram(q, plan)
    formed === nothing && return setup.keptGram = nothing
    # Into the copies already there where they have the groups' shapes.
    again = kept !== nothing && _sameShapes(kept, groups)
    held = [_isHeldBasis(setup, g, group) for (g, group) in enumerate(groups)]
    U = [held[g] ? group.U :
         again && !kept.held[g] ? copyto!(kept.U[g], group.U) : copy(group.U)
         for (g, group) in enumerate(groups)]
    C = [again ? copyto!(kept.C[g], group.C) : copy(group.C)
         for (g, group) in enumerate(groups)]
    setup.keptGram = _KeptGram(formed.layout, formed.supports, formed.columns,
                               U, held, C, formed.gram, formed.factored)
    return formed
end

# Whether group g's columns are those of a basis that the setup holds, or of
# the group on it (`_HeldBasis`'s `folded`).
_isHeldBasis(setup::SolveSetup, g::Integer, group)::Bool =
    any(setup.bases) do holds
        haskey(holds, g) || return false
        (; columns, folded) = holds[g]
        return columns === group.U ||
               (folded !== nothing && folded.form.group.U === group.U)
    end

# Whether the kept copies have the groups' shapes, so that the groups can be
# copied into them: a `SolveSetup` may have served another slot, or another
# Lagrangian, since they were made.
_sameShapes(kept::_KeptGram, groups)::Bool =
    length(kept.U) == length(groups) &&
    all(size(U) == size(group.U) && typeof(U) == typeof(group.U) &&
        size(C) == size(group.C) && typeof(C) == typeof(group.C)
        for (group, U, C) in zip(groups, kept.U, kept.C))

_sameSetup(a::DirectSolve, b::DirectSolve)::Bool =
    a.smallDiagonal == b.smallDiagonal &&
    a.smallPivot == b.smallPivot &&
    a.coreTolerance == b.coreTolerance &&
    a.pointwise == b.pointwise &&
    a.ruleTolerance == b.ruleTolerance &&
    a.ruleIterations == b.ruleIterations &&
    a.ruleSchurLimit == b.ruleSchurLimit &&
    a.merged == b.merged &&
    # (A merged setup's point is made by these as well, the merged solve's
    # limits among them, its rule point keeping the method of its solves; a
    # bordered setup by none of them.)
    (!a.merged || (a.amplification == b.amplification &&
                   a.ruleRefinementSteps == b.ruleRefinementSteps &&
                   _mergedLimits(a) == _mergedLimits(b)))
# (A setup of conjugate gradients with the span, kept by a method `a`,
# serves a method `b` of the same preconditioner and deflation whose
# tolerance is no tighter: the span's own solve is as accurate as b asks.)
_sameSetup(a::ConjugateGradient, b::ConjugateGradient)::Bool =
    a.tolerance <= b.tolerance &&
    a.preconditioner === b.preconditioner &&
    a.pointwise == b.pointwise &&
    a.stiffness == b.stiffness &&
    a.coreTolerance == b.coreTolerance &&
    a.preconditionerColumns === b.preconditionerColumns
_sameSetup(a::SolveMethod, b::SolveMethod)::Bool = false

# What a direct definite check of an evaluation slot starts from, with the
# wall's span `wall` where it names one (checked, `_slotWall`), given the
# setup that the caller holds of the slot's solve (`kept`; `_keptSetup`):
# that setup's (`_setupCheckStart`) where its span is the check's
# (`_sameSpan`), or nothing. For the check on the wall's complement, the
# setup itself where the slot's solve by conjugate gradients eliminated
# that span, whose corrected span the check shares
# (`_wallComplementCheck`).
function _keptSystems(kept, method::EigenMethod, workspace::Workspace,
                      wall::Union{Nothing, AbstractMatrix} = nothing)::Any
    kept === nothing && return nothing
    _sameSpan(kept, wall) || return nothing
    # (A setup that holds stiff columns has the span eliminated on the
    # quadratic which holds them: its complement is off the columns too,
    # and the check makes its own.)
    method isa WallComplement &&
        return kept isa _WallSetup{<:_ComplementProducts} &&
               kept.inner.stiff === nothing ? kept : nothing
    method isa Union{DirectEigen, InertiaCount} || return nothing
    return _setupCheckStart(kept, method, workspace)
end
