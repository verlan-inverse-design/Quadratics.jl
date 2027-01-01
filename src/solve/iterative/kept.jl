# Conjugate gradients' set-up kept from one call to the next (developer
# notes §7).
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
# makes its own, bit for bit (but where that call holds columns chunk by
# chunk, chunked.jl, which a kept set-up holds over every row: then to the
# method's tolerance); a result counts the products of the parts its call
# made, the deflation space's among them.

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
_servesCG(kept::_CGKept, method::ConjugateGradient)::Bool =
    _sharesCGSetup(kept.method, method)
_servesCG(kept, method)::Bool = false
_sharesCGSetup(a::ConjugateGradient, b::ConjugateGradient)::Bool =
    a.preconditioner === b.preconditioner &&
    a.pointwise == b.pointwise &&
    a.stiffness == b.stiffness &&
    a.coreTolerance == b.coreTolerance &&
    a.preconditionerColumns === b.preconditionerColumns &&
    a.curvatureTolerance == b.curvatureTolerance
_sameDirections(a, b)::Bool =
    a === nothing ? b === nothing :
    b !== nothing && size(a) == size(b) && isequal(a, b)

# The stiff columns' structure of q (`_stiffHeld`) and whether this call
# made it, whose products are then the call's to count: from `kept` where a
# caller keeps the set-up, made at the first call. `split`, `given`: as
# `_stiffHeld` takes them, for a call that keeps nothing (a kept set-up is
# the whole quadratic's).
function _keptStiff!(kept::Union{Nothing, _CGKept},
                     method::ConjugateGradient, q::Quadratic,
                     plan; split::Bool = false, given::Quadratic = q
                     )::Tuple{Any, Bool}
    kept === nothing &&
        return _stiffHeld(method, q, plan; split, given), true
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
# direct solve's (src/qcqp/slots.jl): its method; no span; and nothing
# for a direct check to start from.
_setupMethod(kept::_CGKept)::SolveMethod = kept.method
_sameSpan(::_CGKept, wall)::Bool = wall === nothing
_setupSpan(::_CGKept)::Nothing = nothing
_setupCheckStart(::_CGKept, method, workspace::Workspace)::Nothing = nothing
