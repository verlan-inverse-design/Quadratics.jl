# The rule parts in the operations of a quadratic (developer notes §11): the
# products, energies, norm bound and dense form of its rule operator, the sum
# of its rule terms and of its couplings on rule ports. Plain couplings (port
# 1 on both sides) are pointwise entries of A and stay with the couplings
# (src/quadratic/operations.jl).

# out += α·R_q·V for a vector or a matrix V over the flat x, R_q the rule
# operator of q: each term's R(ϑ) on its block, and every coupling on a rule's
# port j ≥ 2, A[package, (j, pixel)] = a, which needs the port's values LⱼV
# and its adjoint. A term whose product the package forms from its ports'
# values shares them with its port couplings (`_sharedPortProduct!`): one
# product with each port and one with its adjoint per column, where the term
# and its couplings took two of each.
function _applyRules!(out::AbstractVecOrMat, q::Quadratic,
                      V::AbstractVecOrMat, α::Real = true)::AbstractVecOrMat
    q.rules === nothing && return out
    isMixed(q) && return _applyMixedRules!(out, q, V, α)
    T = promote_type(eltype(out), eltype(V))
    shared = falses(length(q.rules))
    for (r, term) in enumerate(q.rules)
        if length(term.blocks) > 1                 # over variable fields
            rows = _termRows(q.layout, term)
            Vb = _ruleRows(V, rows)
            Y = _fieldsProduct!(similar(Vb, T), term.rule, term.ϑ, Vb,
                                length(term.blocks))
            _rowView(out, rows) .+= α .* Y
            continue
        end
        rows = blockRange(q.layout, first(term.blocks))
        Vb = _ruleRows(V, rows)
        if _sharesPortValues(q, r, Vb, T)
            shared[r] = true
            _sharedPortProduct!(out, q, r, V, Vb, α)
            continue
        end
        Y = _applied(applyRule!, similar(Vb, T), term.rule, term.ϑ, Vb)
        _rowView(out, rows) .+= α .* Y
    end
    _applyPortCouplings!(out, q, V, α; skip = shared)
    return out
end

# The same for a mixed quadratic, whose rules act on the coordinates of
# their blocks (complex on complex blocks; an improper parameter's part
# with them, `_widelyLinearProduct!`) and whose port couplings join
# coordinates: V's coordinates gathered, the products formed on them, and
# their real and imaginary parts written back to the rows, the real part
# alone on real blocks (Π, developer notes §3).
function _applyMixedRules!(out::AbstractVecOrMat, q::Quadratic,
                           V::AbstractVecOrMat,
                           α::Real)::AbstractVecOrMat
    layout = _coordinateLayout(q.layout)
    Z = _gatherCoordinates(V, q.layout, nothing)
    W = fill!(similar(Z), 0)
    shared = falses(length(q.rules))
    for (r, term) in enumerate(q.rules)
        rows = blockRange(layout, _termBlock(term, "a mixed quadratic"))
        Zb = _ruleRows(Z, rows)
        if _sharesPortValues(q, r, Zb, eltype(Zb))
            shared[r] = true
            _sharedPortProduct!(W, q, r, Z, Zb, α; layout)
            continue
        end
        _rowView(W, rows) .+= α .* _widelyLinearProduct!(similar(Zb),
                                                         term.rule, term.ϑ,
                                                         Zb)
    end
    _applyPortCouplings!(W, q, Z, α; layout, skip = shared)
    _addRealified!(out, q.layout, nothing, W, true)
    return out
end

# Σⱼ fⱼᴴR_qfⱼ over the columns of F (or a vector), real. A mixed
# quadratic's on the coordinates of F, as its products (`_applyMixedRules!`):
# Re⟨f, R f⟩ is the form of an improper parameter as of any other. A term
# whose product the package forms from its ports' values takes its energy
# from them alone, Σⱼ Re⟨LⱼF, Wⱼ⟩ with Wⱼ the combination port j receives,
# and its port couplings' energies read them too (`_sharedPortEnergy`): one
# product with each port per column, where Rf took one with each port and
# one with its adjoint, and the couplings one more with their ports.
function _ruleEnergy(q::Quadratic, F::AbstractVecOrMat)::Real
    energy = zero(real(promote_type(eltype(q), eltype(F))))
    q.rules === nothing && return energy
    layout = isMixed(q) ? _coordinateLayout(q.layout) : q.layout
    isMixed(q) && (F = _gatherCoordinates(F, q.layout, nothing))
    shared = falses(length(q.rules))
    for (r, term) in enumerate(q.rules)
        if length(term.blocks) > 1                 # over variable fields
            Fb = _ruleRows(F, _termRows(layout, term))
            energy += _fieldsEnergy(term.rule, term.ϑ, Fb,
                                    length(term.blocks),
                                    promote_type(eltype(q), eltype(F)))
            continue
        end
        Fb = _ruleRows(F, blockRange(layout, first(term.blocks)))
        if _formsPortProduct(term, Fb, isMixed(q) ? eltype(Fb) :
                             promote_type(eltype(q), eltype(F)))
            shared[r] = true
            energy += _sharedPortEnergy(q, r, F, Fb)
            continue
        end
        Y = isMixed(q) ?
            _widelyLinearProduct!(similar(Fb), term.rule, term.ϑ, Fb) :
            _applied(applyRule!,
                     similar(Fb, promote_type(eltype(q), eltype(F))),
                     term.rule, term.ϑ, Fb)
        energy += real(_sumOf(_innerTerm, Fb, Y))
    end
    for (r, j, couplings) in _portCouplingGroups(q)
        shared[r] && continue
        energy = _addPortCouplingEnergy(energy, q, couplings, F,
                                        _portValues(q, r, j, F; layout))
    end
    return energy
end

# conj(a) conj(ξ) b, the coupling term of an entry conj(ξ) (`_portEntries`).
_conjugateCouplingTerm(a::Number, ξ::Number, b::Number)::Number =
    _couplingTerm(a, conj(ξ), b)

# =============================================================================
# The rule over variable fields
# =============================================================================

# Y = R̃(ϑ)X for a port rule over `fields` variable fields (`RuleTerm(blocks,
# …)`), X over the term's blocks: field f of column c on rows
# (f − 1)m + 1:fm, m the rule's pixels, so that X's rows reshaped m × fk
# hold field f of column c in column f + (c − 1)·fields, with no gather. Each
# port's values LₗX_g of every field and column come from one product
# (`_fieldsPortValues`), and Y_f = W_f1 + Σⱼ LⱼᴴW_fj from one product with
# each port's adjoint, where W_fj = Σ_gl ϑ[(f − 1)r + j, (g − 1)r + l] ∘
# LₗX_g is the combination that port j of field f receives
# (`_fieldsCombination!`).
function _fieldsProduct!(Y::AbstractVecOrMat, rule::RulePart,
                         ϑ::PortParameter, X::AbstractVecOrMat,
                         fields::Integer)::AbstractVecOrMat
    r = portCount(rule)
    m = size(X, 1) ÷ fields
    width = fields * size(X, 2)
    Xm = reshape(_dense(X), m, width)
    Ym = reshape(Y, m, width)
    Z = [_fieldsPortValues(rule, l, Xm, eltype(Y)) for l in 2:r]
    _fieldsCombination!(Ym, ϑ, Xm, Z, fields, 1)
    if r > 1
        W = similar(Ym)
        for j in 2:r
            _fieldsCombination!(W, ϑ, Xm, Z, fields, j)
            Ym .+= _applied(applyPortAdjoint!, similar(W), rule, j, W)
        end
    end
    return Y
end

# Σ_c x_cᴴR̃(ϑ)x_c over the columns of F (or a vector) for a port rule over
# `fields` variable fields, from its ports' values alone: Σ_fj Re⟨LⱼF_f,
# W_fj⟩, with L₁ = I and W_fj the combination port j of field f receives,
# products in T.
function _fieldsEnergy(rule::RulePart, ϑ::PortParameter, F::AbstractVecOrMat,
                       fields::Integer, ::Type{T})::Real where {T}
    r = portCount(rule)
    m = size(F, 1) ÷ fields
    Fm = reshape(_dense(F), m, fields * size(F, 2))
    Z = [_fieldsPortValues(rule, l, Fm, T) for l in 2:r]
    W = similar(Fm, T)
    energy = zero(real(T))
    for j in 1:r
        _fieldsCombination!(W, ϑ, Fm, Z, fields, j)
        energy += real(_sumOf(_innerTerm, j == 1 ? Fm : Z[j - 1], W))
    end
    return energy
end

# A dense array of X's entries, for a reshape that the ports take as one
# (a view, whose reshape is a wrapper, copied).
_dense(X::AbstractArray)::DenseArray = X isa DenseArray ? X : copy(X)

# LₗX of every column of Xm (m × fields·k: every field of every column) in
# T, one product with port l.
(_fieldsPortValues(rule::RulePart, l::Integer, Xm::AbstractMatrix,
                   ::Type{T})::AbstractMatrix) where {T} =
    _applied(applyPort!, similar(Xm, T), rule, l, Xm)

# W's columns of field f (every fields-th, from f) = Σ_gl ϑ[(f − 1)r + j,
# (g − 1)r + l] ∘ (port l's values of field g), for every field f: the
# combination port j receives, with X on port 1 and Z[l − 1] on port l ≥ 2
# (m × fields·k, as `_fieldsProduct!` holds them).
function _fieldsCombination!(W::AbstractMatrix, ϑ::PortParameter,
                             X::AbstractMatrix, Z::AbstractVector,
                             fields::Integer, j::Integer)::AbstractMatrix
    r = length(Z) + 1
    columns(g) = g:fields:size(X, 2)
    for f in 1:fields
        Wf = view(W, :, columns(f))
        J = (f - 1) * r + j
        for g in 1:fields, l in 1:r
            values = l == 1 ? view(X, :, columns(g)) :
                              view(Z[l - 1], :, columns(g))
            θ = view(ϑ.blocks, :, J, (g - 1) * r + l)
            g == 1 && l == 1 ? (Wf .= θ .* values) : (Wf .+= θ .* values)
        end
    end
    return W
end

# The parameter of field f alone, the diagonal block of the fields' (order
# r per pixel): what a preconditioner of the rule sees of that field
# (`_rulePreconditioners`).
_fieldParameter(ϑ::PortParameter, r::Integer, f::Integer)::PortParameter =
    PortParameter(ϑ.blocks[:, (f - 1) * r .+ (1:r), (f - 1) * r .+ (1:r)])

# =============================================================================
# Port values shared by a term and its port couplings
# =============================================================================

# Whether rule term r of q shares its ports' values with its port couplings
# in the products (`_sharedPortProduct!`): it has couplings on ports j ≥ 2,
# and the package forms its product from port values (`_formsPortProduct`),
# for vectors like X over its block and a product in T.
_sharesPortValues(q::Quadratic, r::Integer, X::AbstractVecOrMat,
                  T::Type)::Bool =
    any(group -> first(group) == r, _portCouplingGroups(q)) &&
    _formsPortProduct(q.rules[r], X, T)

# Whether the package forms rule term `term`'s product from its ports'
# values, for vectors like X over its block and a product in T (written into
# `similar(X, T)`, whose type the dispatch sees): a port rule at a port
# parameter, or at an improper parameter around one, whose rule defines no
# applyRule! of its own (`_packageProduct`; for a realified rule, its rule's
# on the complex coordinates, which its product gathers).
function _formsPortProduct(term::RuleTerm, X::AbstractVecOrMat,
                           T::Type)::Bool
    proper, _ = _portParts(term.ϑ)
    proper isa PortParameter || return false
    empty = ntuple(_ -> 0, ndims(X))
    term.rule isa _RealifiedRule ||
        return _packageProduct(similar(X, T, empty), term.rule, proper, X)
    like = similar(X, complex(eltype(X)), empty)
    return _packageProduct(like, term.rule.rule, proper, like)
end

# A term's own parameter and its improper part, nothing for none (absent or
# empty).
_portParts(ϑ)::Tuple = (ϑ, nothing)
_portParts(ϑ::ImproperParameter)::Tuple =
    (ϑ.proper, isempty(ϑ.K) ? nothing : ϑ.K)

# out += α·(R(ϑ)V_b + rule r's port couplings·V) for a term whose product
# the package forms (`_formsPortProduct`), with each port's values
# Zₗ = LₗV_b formed once: port j's combination Wⱼ = Σₗ ϑⱼₗZₗ (with the
# improper part's) and its couplings' inputs conj(a)V[package] go through one
# product with the port's adjoint, and the couplings' outputs a·Zⱼ read the
# values. On a realified rule's rows the values are the complex
# coordinates', realified for its couplings, whose inputs come back complex.
# Vb is V's rows of the block (`_ruleRows`), and `layout` V's (a mixed
# quadratic's coordinates). The sums of `_portRuleProduct!` and
# `_applyPortCouplings!`, in another order.
function _sharedPortProduct!(out::AbstractVecOrMat, q::Quadratic,
                             r::Integer, V::AbstractVecOrMat,
                             Vb::AbstractVecOrMat, α::Real;
                             layout::BlockLayout = q.layout
                             )::AbstractVecOrMat
    term = q.rules[r]
    realified = term.rule isa _RealifiedRule
    rule = realified ? term.rule.rule : term.rule
    proper, K = _portParts(term.ϑ)
    X = realified ? _complexRows(Vb) : Vb
    T = promote_type(eltype(proper.blocks), eltype(X),
                     K === nothing ? Bool : eltype(K))
    Y = _portProductWith!(similar(X, T), rule, proper, K, X,
                          (j, W, Zj) -> _addSharedCouplings!(
                              out, W, q, r, j, Zj, V, α, realified))
    rows = blockRange(layout, _termBlock(term, "port couplings"))
    _rowView(out, rows) .+= α .* (realified ? _realifiedRows(Y) : Y)
    return out
end

# Y = R(ϑ)X for a port rule whose product the package forms, at its own
# parameter `proper` with the improper part K (nothing for none): each
# port's values Zₗ = LₗX formed once, and port j's combination Wⱼ through one
# product with its adjoint after `atPort(j, Wⱼ, Zⱼ)`, which may read the
# values and add to Wⱼ (a term's couplings, `_sharedPortProduct!`).
function _portProductWith!(Y::AbstractVecOrMat, rule::RulePart,
                           proper::PortParameter, K, X::AbstractVecOrMat,
                           atPort)::AbstractVecOrMat
    Z = [_applied(applyPort!, similar(X, eltype(Y)), rule, l, X)
         for l in 2:portCount(rule)]
    _portCombination!(Y, proper, X, Z, 1)
    K === nothing || _addImproperCombination!(Y, K, X, Z, 1)
    W = similar(Y)
    for j in 2:portCount(rule)
        _portCombination!(W, proper, X, Z, j)
        K === nothing || _addImproperCombination!(W, K, X, Z, j)
        atPort(j, W, Z[j - 1])
        Y .+= _applied(applyPortAdjoint!, similar(W), rule, j, W)
    end
    return Y
end

# The port couplings of rule r on port j, with the port's values Zⱼ: their
# outputs, out[package] += α a Zⱼ[pixels] (of the values realified, on a
# realified rule's rows), and their adjoint's inputs conj(a)V[package] at the
# pixels, added to W, port j's combination (on a realified rule's rows
# gathered into complex coordinates first).
function _addSharedCouplings!(out::AbstractVecOrMat, W::AbstractVecOrMat,
                              q::Quadratic, r::Integer, j::Integer,
                              Zj::AbstractVecOrMat, V::AbstractVecOrMat,
                              α::Real, realified::Bool)::AbstractVecOrMat
    for (rule, port, couplings) in _portCouplingGroups(q)
        (rule == r && port == j) || continue
        values = realified ? _realifiedRows(Zj) : Zj
        inputs = realified ? fill!(similar(values), 0) : W
        for c in couplings
            (packageSide, pixels), ξ, conjugated = _portEntries(q, c)
            if conjugated                          # a = conj(ξ)
                _rowView(out, packageSide) .+=
                    α .* conj.(ξ) .* _rowView(values, pixels)
                _rowView(inputs, pixels) .+= ξ .* _rowView(V, packageSide)
            else                                   # a = ξ
                _rowView(out, packageSide) .+=
                    α .* ξ .* _rowView(values, pixels)
                _rowView(inputs, pixels) .+=
                    conj.(ξ) .* _rowView(V, packageSide)
            end
        end
        realified && (W .+= _complexRows(inputs))
    end
    return out
end

# Rule term r's energy Σⱼ fⱼᴴR(ϑ)fⱼ over the columns of F, and its port
# couplings', from its ports' values alone (`_formsPortProduct`):
# Σⱼ Re⟨Zⱼ, Wⱼ⟩ with Z₁ = F_b, Zₗ = LₗF_b and Wⱼ = Σₗ ϑⱼₗZₗ (with the improper
# part's), and each coupling's 2 Re⟨F[package], a Zⱼ[pixels]⟩. On a realified
# rule's rows, on the complex coordinates: the real Re⟨x, R̂x⟩ of the rows is
# the complex Re⟨x, R x⟩. F_b is F's rows of the block (`_ruleRows`).
function _sharedPortEnergy(q::Quadratic, r::Integer, F::AbstractVecOrMat,
                           Fb::AbstractVecOrMat)::Real
    term = q.rules[r]
    realified = term.rule isa _RealifiedRule
    rule = realified ? term.rule.rule : term.rule
    proper, K = _portParts(term.ϑ)
    X = realified ? _complexRows(Fb) : Fb
    T = promote_type(eltype(proper.blocks), eltype(X),
                     K === nothing ? Bool : eltype(K))
    Z = [_applied(applyPort!, similar(X, T), rule, l, X)
         for l in 2:portCount(rule)]
    W = similar(X, T)
    energy = zero(real(promote_type(eltype(q), eltype(F))))
    for j in 1:portCount(rule)
        _portCombination!(W, proper, X, Z, j)
        K === nothing || _addImproperCombination!(W, K, X, Z, j)
        energy += real(_sumOf(_innerTerm, j == 1 ? X : Z[j - 1], W))
    end
    for (rule₀, j, couplings) in _portCouplingGroups(q)
        rule₀ == r || continue
        energy = _addPortCouplingEnergy(energy, q, couplings, F,
                                        realified ?
                                        _realifiedRows(Z[j - 1]) :
                                        Z[j - 1])
    end
    return energy
end

# energy + the energy of port couplings, from their port's values Z (as the
# couplings' pixels index them): Σ 2 Re⟨F[package], a Z[pixels]⟩, added
# coupling by coupling.
function _addPortCouplingEnergy(energy::Real, q::Quadratic,
                                couplings::Vector{Int}, F::AbstractVecOrMat,
                                Z::AbstractVecOrMat)::Real
    for c in couplings
        (packageSide, pixels), ξ, conjugated = _portEntries(q, c)
        Fp, Zp = _rowView(F, packageSide), _rowView(Z, pixels)
        energy += 2 * real(conjugated ?
                           _sumOf(_conjugateCouplingTerm, Fp, ξ, Zp) :
                           _sumOf(_couplingTerm, Fp, ξ, Zp))
    end
    return energy
end

# A bound on ‖R_q‖₂: each term's (`ruleNorms`, `_ruleNorms(q, norms)` when
# nothing) and each port coupling's, max|a|·‖Lⱼ‖ (its block [0 B; Bᴴ 0] has
# the norm of B, a selection of rows of Lⱼ scaled by a), with ‖Lⱼ‖ from each
# term's norms that no parameter changes, `norms` (`_RuleNorms`). With a rule
# that gives no bounds, an estimate (on the quadratic's device and in its
# element type); without `ruleNorms` and `norms` they are formed here, each
# once (`_keptRuleNorms`: a port's norm serves its rule's bound and its
# couplings').
function _rulesNormBound(q::Quadratic{T}, ruleNorms = nothing;
                         norms = nothing)::real(T) where {T}
    RealT = real(T)
    q.rules === nothing && return zero(RealT)
    # (Not a default `ruleNorms = _ruleNorms(q, norms)`: norms come later.)
    if ruleNorms === nothing
        norms === nothing && (norms = _keptRuleNorms(q))
        ruleNorms = _ruleNorms(q, norms)
    end
    bound = sum(ruleNorms; init = zero(RealT))
    for (r, j, couplings) in _portCouplingGroups(q)
        term = q.rules[r]
        normL = RealT(_portNorm(term.rule, term.ϑ, j, _ruleLike(q, term),
                                norms === nothing ? nothing : norms[r]))
        for c in couplings
            coupling = q.couplings[q.ruleStructure.ruleCouplings[c][1]]
            bound += _maxAbs(coupling.ξ) * normL
        end
    end
    return bound
end

# Each rule term's bound on ‖R(ϑ)‖₂ (ruleNormBound), in term order: an
# estimate from products for a rule that gives no bounds, so a caller that
# needs them more than once forms them once and passes them on
# (`_normBound`, `_rulesNormBound`, `_scaleRuleRows!`); with each term's
# norms that no parameter changes from `norms` (`_RuleNorms`) when given.
function _ruleNorms(q::Quadratic{T},
                    norms = nothing)::Vector{real(T)} where {T}
    RealT = real(T)
    q.rules === nothing && return RealT[]
    return RealT[RealT(_termNormBound(term, _ruleLike(q, term),
                                      norms === nothing ? nothing : norms[r]))
                 for (r, term) in enumerate(q.rules)]
end

# Each rule term's norms that no parameter changes (`_RuleNorms`), each
# formed once: those its bound reads, and those of the ports that carry
# couplings. `everyWeight` as for `_RuleNorms`.
function _keptRuleNorms(q::Quadratic;
                        everyWeight::Bool = false)::Vector{_RuleNorms}
    q.rules === nothing && return _RuleNorms[]
    ports = _couplingPorts(q)
    # A rule over variable fields takes the package's bound, which reads
    # every port's norm (`_termNormBound`).
    return [_RuleNorms(term.rule, term.ϑ, _ruleLike(q, term),
                       length(term.blocks) > 1 ?
                       collect(2:portCount(term.rule)) : ports[r];
                       everyWeight)
            for (r, term) in enumerate(q.rules)]
end

# An array like the vectors that a rule term's products take, for its
# norms' estimates: the quadratic's, but complex on a complex block of a
# mixed quadratic.
_ruleLike(q::Quadratic, term::RuleTerm)::AbstractArray =
    _isComplexBlock(q.layout, first(term.blocks)) ?
    _complexArrayLike(term.ϑ, _typedPrototype(q)) : _typedPrototype(q)

# The ports j ≥ 2 of each rule term that carry couplings, in term order.
function _couplingPorts(q::Quadratic)::Vector{Vector{Int}}
    ports = [Int[] for _ in something(q.rules, ())]
    for (r, j, _) in _portCouplingGroups(q)
        push!(ports[r], j)
    end
    return ports
end

# Whether `_rulesNormBound(q)` is a bound (`hasNormBound`): every rule
# term's norm is its rule's bound (`_ruleBounded`), and so is the norm of
# every port that carries a coupling.
function _rulesBounded(q::Quadratic)::Bool
    all(term -> length(term.blocks) > 1 ?
                _packageBounded(term.rule, term.ϑ) :
                _ruleBounded(term.rule, term.ϑ), q.rules) || return false
    return all(((r, j, _),) -> portNormBound(q.rules[r].rule, j) !== nothing,
               _portCouplingGroups(q))
end

# Whether `ruleNormBound(rule, ϑ)` is a bound: a rule's own is, by the
# interface's contract; the package's (`_packageNormBound`) is for the
# built-in kinds at a parameter of their kind where the rule gives ‖R₀‖ (or
# its weight is zero) or every port's norm, and an estimate is not. At an
# improper parameter, the proper part's must be, and with an improper part
# every port's norm (`_improperBounded`).
function _ruleBounded(rule::RulePart, ϑ)::Bool
    ϑ isa ImproperParameter && return _improperBounded(rule, ϑ)
    return !_genericNormBound(rule, ϑ) || _packageBounded(rule, ϑ)
end

_packageBounded(rule::RulePart, ϑ)::Bool = false
_packageBounded(rule::OperatorRule, ϑ::DiagonalParameter)::Bool =
    iszero(ϑ.weight) || operatorNormBound(rule) !== nothing
_packageBounded(rule::PortRule, ϑ::PortParameter)::Bool =
    all(j -> portNormBound(rule, j) !== nothing, 2:portCount(rule))

# Q[2:end, 2:end] −= R_q, densely (homogeneousMatrix: tests and small
# examples): each term by products with the identity of its block, each port
# coupling by the rows of the dense port it selects.
function _subtractDenseRules!(Q::AbstractMatrix, q::Quadratic{T}
                              )::AbstractMatrix where {T}
    q.rules === nothing && return Q
    for term in q.rules
        rows = _termRows(q.layout, term)
        identity = _identityOn(Q, T, length(rows))
        R = length(term.blocks) > 1 ?
            _fieldsProduct!(similar(identity), term.rule, term.ϑ, identity,
                            length(term.blocks)) :
            _applied(applyRule!, similar(identity), term.rule, term.ϑ,
                     identity)
        view(Q, 1 .+ rows, 1 .+ rows) .-= R
    end
    for (r, j, couplings) in _portCouplingGroups(q)
        term = q.rules[r]
        rows = blockRange(q.layout, _termBlock(term, "port couplings"))
        identity = _identityOn(Q, T, length(rows))
        L = _applied(applyPort!, similar(identity), term.rule, j, identity)
        for c in couplings
            (packageSide, pixels), ξ, conjugated = _portEntries(q, c)
            a = conjugated ? conj.(ξ) : ξ
            B = a .* view(L, pixels, :)              # A[package, rule block]
            view(Q, 1 .+ packageSide, 1 .+ rows) .-= B
            view(Q, 1 .+ rows, 1 .+ packageSide) .-= B'
        end
    end
    return Q
end

# =============================================================================
# Helpers
# =============================================================================

# out += α·(the port couplings)·V: for each rule port j ≥ 2 with couplings,
# Z = LⱼV_b once, then per coupling out[package] += α a Z[pixels] and the
# adjoint's input Y[pixels] += conj(a) V[package] (collision-free within a
# coupling, one coupling after another), and out_b += α LⱼᴴY. The rules
# marked in `skip` are left out (their products shared their ports' values
# with these couplings, `_sharedPortProduct!`). A caller whose V is zero on
# the rule blocks' rows passes `forward = false`, and one whose V is zero on
# the package side `adjoint = false`: the products with the ports, or with
# their adjoints, would only form zeros.
function _applyPortCouplings!(out::AbstractVecOrMat, q::Quadratic,
                              V::AbstractVecOrMat, α::Real;
                              layout::BlockLayout = q.layout,
                              skip = nothing, forward::Bool = true,
                              adjoint::Bool = true)::AbstractVecOrMat
    for (r, j, couplings) in _portCouplingGroups(q)
        skip === nothing || !skip[r] || continue
        term = q.rules[r]
        rows = blockRange(layout, _termBlock(term, "port couplings"))
        Z = forward ? _portValues(q, r, j, V; layout) : nothing
        Y = adjoint ? fill!(_portValuesLike(q, V, length(rows)), 0) : nothing
        for c in couplings
            (packageSide, pixels), ξ, conjugated = _portEntries(q, c)
            if conjugated                          # a = conj(ξ)
                forward && (_rowView(out, packageSide) .+=
                                α .* conj.(ξ) .* _rowView(Z, pixels))
                adjoint && (_rowView(Y, pixels) .+=
                                ξ .* _rowView(V, packageSide))
            else                                   # a = ξ
                forward && (_rowView(out, packageSide) .+=
                                α .* ξ .* _rowView(Z, pixels))
                adjoint && (_rowView(Y, pixels) .+=
                                conj.(ξ) .* _rowView(V, packageSide))
            end
        end
        adjoint || continue
        product = _applied(applyPortAdjoint!, similar(Y), term.rule, j, Y)
        _rowView(out, rows) .+= α .* product
    end
    return out
end

# An array for m port values of the columns of V (a vector for a vector),
# in the element type of V's port values (`_portValues`).
function _portValuesLike(q::Quadratic, V::AbstractVecOrMat,
                         m::Integer)::AbstractVecOrMat
    T = promote_type(eltype(q), eltype(V))
    return V isa AbstractVector ? similar(V, T, m) :
                                  similar(V, T, m, size(V, 2))
end

# The couplings on rule ports j ≥ 2, grouped by (rule, port), in that order:
# (rule, port, positions in ruleCouplings), formed with the rule structure;
# empty for a quadratic without them.
_portCouplingGroups(q::Quadratic)::Vector{Tuple{Int, Int, Vector{Int}}} =
    q.ruleStructure === nothing ? _NO_PORT_GROUPS : q.ruleStructure.portGroups
const _NO_PORT_GROUPS = Tuple{Int, Int, Vector{Int}}[]      # never written

# The values LⱼF_b of port j of rule r for the columns of F (over the flat
# x, or a mixed quadratic's coordinates with their `layout`), m × k (or m).
function _portValues(q::Quadratic, r::Integer, j::Integer,
                     F::AbstractVecOrMat;
                     layout::BlockLayout = q.layout)::AbstractVecOrMat
    term = q.rules[r]
    Fb = _ruleRows(F, blockRange(layout, _termBlock(term, "port couplings")))
    T = promote_type(eltype(q), eltype(F))
    return _applied(applyPort!, similar(Fb, T), term.rule, j, Fb)
end

# The index sets of the rule coupling at `position` (its package side in the
# flat x, its pixels), its values ξ, and whether its entries
# a = A[package, (port, pixel)] are conj(ξ) (the package side is the
# coupling's second block) rather than ξ: the products conjugate inside their
# broadcasts, where a conjugated copy cost an array per coupling and call.
function _portEntries(q::Quadratic, position::Integer)::Tuple
    c, _, _, block = q.ruleStructure.ruleCouplings[position]
    x = q.couplings[c]
    return q.ruleStructure.indices[position], x.ξ, x.k != block
end

# The rows of a vector or matrix over one block, contiguous (a view when they
# are all of it, a copy otherwise), for the rule's products: an FFT or a
# factorization may need contiguous columns.
function _ruleRows(X::AbstractVecOrMat,
                   rows::UnitRange{Int})::AbstractVecOrMat
    rows == axes(X, 1) && return X
    return copy(_rowView(X, rows))
end

# The m × m identity on the device of `like`.
function _identityOn(like::AbstractArray, ::Type{T},
                     m::Integer)::AbstractMatrix where {T}
    identity = fill!(similar(like, T, m, m), 0)
    m > 0 && (view(identity, 1:(m + 1):m^2) .= 1)
    return identity
end
