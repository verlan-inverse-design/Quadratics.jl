# The operations on a quadratic (developer notes §2): lifted arrays, the
# value and the pairing with a moment matrix, the homogeneous product, the
# operator A, and the couplings' gathers and scatters behind them.

# -----------------------------------------------------------------------------
# Lifted (homogeneous) arrays
# -----------------------------------------------------------------------------

Base.size(F̂::Lifted)::Tuple{Int, Int} =
    (size(F̂.body, 1) + 1, size(F̂.body, 2))
Base.eltype(F̂::Lifted)::Type = promote_type(eltype(F̂.top), eltype(F̂.body))
(Base.similar(F̂::Lifted, ::Type{T})::Lifted) where {T} =
    Lifted(similar(F̂.top, T), similar(F̂.body, T))
Adapt.adapt_structure(to, F̂::Lifted)::Lifted =
    Lifted(adapt(to, F̂.top), adapt(to, F̂.body))

"""
    lift(x)
    lift(x, Y)

Homogeneous lifts: `lift(x)` is x̂ = (1, x) as a one-column
[`Lifted`](@ref), sharing memory with `x`; `lift(x, Y)` is the factor F̂ of
the moment matrix `X̂ = F̂F̂ᴴ = x̂x̂ᴴ + Σₖ ŷₖŷₖᴴ`, where the fields
`ŷₖ = (0, yₖ)` of the wall sources are the columns of `Y`, with no
homogeneous component.
"""
function lift(x::AbstractVector)::Lifted
    top = similar(x, eltype(x), 1)
    fill!(top, 1)
    return Lifted(top, reshape(x, :, 1))
end

function lift(x::AbstractVector, Y::AbstractMatrix)::Lifted
    size(Y, 1) == length(x) || throw(DimensionMismatch(
        "x has length $(length(x)) but Y has $(size(Y, 1)) rows"))
    like = _meetingArray("lift", x, Y)                   # x and Y on one device
    x, Y = _movedTo(like, x), _movedTo(like, Y)
    T = promote_type(eltype(x), eltype(Y))
    top = similar(x, T, 1 + size(Y, 2))
    fill!(top, 0)
    fill!(view(top, 1:1), 1)
    return Lifted(top, hcat(x, Y))
end

# -----------------------------------------------------------------------------
# Pairing with moment matrices (the primary operation)
# -----------------------------------------------------------------------------

"""
    evaluate(q, x)

The value q(x), the pairing of `q` with the rank-one moment matrix `x̂x̂ᴴ`.
Each part is evaluated on its own, the factored part as `ζᴴCζ` with
`ζ = Uᴴx + β`, which keeps squared residuals exact.
"""
function evaluate(q::Quadratic, x::AbstractVector)::Real
    _checkRules(q, "evaluate")
    _checkLength(q, x)
    x = _matchDevice(_deviceArray(q), x, "evaluate", "x")
    value = q.c
    if q.b !== nothing
        value += 2 * real(innerProduct(q.b, x))
    end
    if q.offsets !== nothing                  # −(x − o)ᴴD(x − o), part by part
        value -= sum(part -> _sumOf(_centredEnergy, part.d, x, part.o),
                     q.offsets)
    elseif q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, x)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, x))
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: ζᴴ0ζ = 0
            ζ = _measure(q.layout, group, x) .+ group.β
            value -= real(innerProduct(ζ, multiply(group.C, ζ)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, x))
    return value
end

"""
    pair(q, x, Y)

The trace pairing `Tr(Q̂ X̂)` with the moment matrix `X̂ = x̂x̂ᴴ + Σₖ ŷₖŷₖᴴ` of
the point `x` and the fields `yₖ = A_λ⁻¹wₖ` of the wall sources `wₖ`, the
columns of `Y`:

    c + 2 Re(bᴴx) − Tr(A X),   X = xxᴴ + Σₖ yₖyₖᴴ.

For a constraint this is the point error of the developer notes, §1, a
derivative of the penalized dual; for the objective, the Shor value P̆(X).
`pair(q, x, nothing) == evaluate(q, x)`.
"""
function pair(q::Quadratic, x::AbstractVector, Y::AbstractMatrix)::Real
    _checkRules(q, "pair")
    _checkLength(q, x)
    size(Y, 1) == q.n || throw(DimensionMismatch(
        "Y has $(size(Y, 1)) rows; expected n = $(q.n)"))
    _checkRealified(q, Y)
    like = _deviceArray(q)
    x = _matchDevice(like, x, "pair", "x")
    Y = _matchDevice(like, Y, "pair", "Y")
    value = evaluate(q, x)
    # The fields ŷₖ = (0, yₖ) see only the quadratic part.
    if q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, Y)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, Y))
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: Zᴴ0Z = 0
            Z = _measure(q.layout, group, Y)     # measurements Uᴴyₖ, columns
            value -= real(innerProduct(Z, multiply(group.C, Z)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, Y))
    return value
end

pair(q::Quadratic, x::AbstractVector, ::Nothing)::Real = evaluate(q, x)

"""
    constantTerm(q)
    linearTerm(q)

The constant and the linear coefficient of q as a polynomial, whatever its
storage:

    q(x) = constantTerm(q) + 2 Re(linearTerm(q)ᴴx) − xᴴAx.

The constructor may move part of `c` and `b` into the offsets of the factor
groups (completed squares, see [`Quadratic`](@ref)), so `q.c` and `q.b` are
the stored parts and these the polynomial's: `constantTerm(q)` is q(0) =
c − Σ_t o_tᴴD_t o_t − Σ_g β_gᴴC_gβ_g, with the diagonal's offsets o_t, and
`linearTerm(q)` is b + Σ_t D_t o_t − Σ_g U_gC_gβ_g, a new length-n vector on
q's device.
"""
function constantTerm(q::Quadratic)::Real
    q.lowRank === nothing && return _explicitConstant(q)
    # An equality group's term is βᴴ0β = 0.
    return _explicitConstant(q) -
           sum(group -> group.hard ? zero(real(eltype(q))) :
                        real(innerProduct(group.β,
                                          multiply(group.C, group.β))),
               q.lowRank)
end

(linearTerm(q::Quadratic{T})::AbstractVector) where {T} =
    _stationaryRightHandSide!(similar(_prototype(q), T, q.n), q)

@doc (@doc constantTerm) linearTerm

"""
    hPair(q, F̂::Lifted)

`Tr(Q̂ F̂F̂ᴴ)` for a lifted array with any top row: the general form of
[`pair`](@ref), with `pair(q, x, Y) == hPair(q, lift(x, Y))` up to rounding.
"""
function hPair(q::Quadratic, F̂::Lifted)::Real
    _checkRules(q, "hPair")
    _checkLifted(q, F̂)
    F̂ = _matchDevice(_deviceArray(q), F̂, "hPair", "F̂")
    t, B = F̂.top, F̂.body
    value = q.c * sum(abs2.(t))
    if q.b !== nothing                            # Σⱼ 2 Re(conj(tⱼ) bᴴbodyⱼ)
        value += 2 * real(sum(t .* multiply(B', q.b)))
    end
    if q.offsets !== nothing        # −(bodyⱼ − o tⱼ)ᴴD(bodyⱼ − o tⱼ), by part
        value -= sum(part -> _sumOf(_liftedEnergy, part.d, B, part.o,
                                    transpose(t)),
                     q.offsets)
    elseif q.D !== nothing
        value -= _sumOf(_diagonalEnergy, q.D.diag, B)
    end
    q.couplings === nothing || (value -= _couplingEnergy(q, B))
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: Zᴴ0Z = 0
            Z = _measurements(q.layout, group, F̂)
            value -= real(innerProduct(Z, multiply(group.C, Z)))
        end
    end
    q.rules === nothing || (value -= _ruleEnergy(q, B))
    return value
end

# -----------------------------------------------------------------------------
# The homogeneous matrix–vector product
# -----------------------------------------------------------------------------

"""
    hMul!(Ĝ::Lifted, q, F̂::Lifted)
    hMul(q, F̂::Lifted)

The homogeneous matrix applied column by column, `Ĝ = Q̂ F̂`, with every part
of q (the iterative methods use [`applyA!`](@ref) instead; the Lagrangian's
Hessian builds its columns with this). With `F̂ = lift(x)`, `Ĝ.body` is half
the gradient of q at x: `b − Dx − UC(Uᴴx + β)`, with `−D_t(x − o_t)` for a
diagonal part with offsets, and `−Ξx` and `−R(ϑ)x` for couplings and rules.

`Ĝ` must not alias `F̂`. To evaluate q itself, prefer [`evaluate`](@ref):
recombining `f̂ᴴ(Q̂f̂)` reintroduces the cancellation that the factored storage
avoids. The product is formed on the quadratic's device: an `F̂` elsewhere is
copied there, `hMul` returns its result there, and a `Ĝ` elsewhere receives a
copy, each with a warning (the first time in a session).
"""
function hMul!(Ĝ::Lifted, q::Quadratic, F̂::Lifted)::Lifted
    _checkRules(q, "hMul!")
    (Base.mightalias(Ĝ.top, F̂.top) || Base.mightalias(Ĝ.body, F̂.body)) &&
        throw(ArgumentError("Ĝ must not alias F̂"))
    _checkRealified(q, F̂)
    like = _deviceArray(q)
    F̂ = _matchDevice(like, F̂, "hMul!", "F̂")
    if like !== nothing && !_sameDevice(like, Ĝ.body)  # formed there, copied
        _warnDeviceCopy(
            "hMul!",
            "Ĝ is on $(_deviceName(Ĝ.body)) but the quadratic is on " *
            "$(_deviceName(like)), so the product is formed there and " *
            "copied into Ĝ")
        product = hMul!(Lifted(_similarOnDeviceOf(like, Ĝ.top),
                               _similarOnDeviceOf(like, Ĝ.body)), q, F̂)
        Ĝ.top .= _onDeviceOf(Ĝ.top, product.top)
        Ĝ.body .= _onDeviceOf(Ĝ.body, product.body)
        return Ĝ
    end
    return _hMul!(Ĝ, q, F̂)
end

function hMul(q::Quadratic, F̂::Lifted)::Lifted
    # The product lives with the quadratic.
    F̂ = _matchDevice(_deviceArray(q), F̂, "hMul", "F̂")
    return hMul!(similar(F̂, promote_type(eltype(q), eltype(F̂))), q, F̂)
end

@doc (@doc hMul!) hMul

# -----------------------------------------------------------------------------
# The operator A (the primitive of the iterative methods)
# -----------------------------------------------------------------------------

"""
    applyA!(out, q, V)
    applyA(q, V)

The product with the quadratic part,
`out = A·V = D·V + Ξ·V + U·C·(Uᴴ·V) + R(ϑ)·V`, for a vector or a matrix `V`,
column by column. The iterative methods touch A only through this function;
the factored part is applied as two thin products, never as the dense UCUᴴ,
and each rule part through its own products. `out` must not alias `V`. The
product is formed on the quadratic's device, as for [`hMul!`](@ref).
"""
function applyA!(out::AbstractVecOrMat, q::Quadratic,
                 V::AbstractVecOrMat)::AbstractVecOrMat
    _checkRules(q, "applyA!")
    size(V, 1) == q.n || throw(DimensionMismatch(
        "V has $(size(V, 1)) rows; expected n = $(q.n)"))
    size(out) == size(V) || throw(DimensionMismatch(
        "out has size $(size(out)); V has size $(size(V))"))
    Base.mightalias(out, V) && throw(ArgumentError("out must not alias V"))
    _checkRealified(q, V)
    like = _deviceArray(q)
    V = _matchDevice(like, V, "applyA!", "V")
    if like !== nothing && !_sameDevice(like, out)     # formed there, copied
        _warnDeviceCopy(
            "applyA!",
            "out is on $(_deviceName(out)) but the quadratic is on " *
            "$(_deviceName(like)), so the product is formed there and " *
            "copied into out")
        out .= _onDeviceOf(out,
                           applyA!(_similarOnDeviceOf(like, out), q, V))
        return out
    end
    _applyStored!(out, q, V)
    q.rules === nothing || _applyRules!(out, q, V)
    return out
end

function applyA(q::Quadratic, V::AbstractVecOrMat)::AbstractVecOrMat
    # The product lives with the quadratic.
    V = _matchDevice(_deviceArray(q), V, "applyA", "V")
    return applyA!(similar(V, promote_type(eltype(q), eltype(V))), q, V)
end

@doc (@doc applyA!) applyA

# -----------------------------------------------------------------------------
# Small helpers (all GPU safe)
# -----------------------------------------------------------------------------

# Tr(AB) for square matrices of matching size.
_traceProduct(A, B)::Number = sum(transpose(A) .* B)

# The summands of the pairings: the diagonal's dᵢ|xᵢ|², centred
# dᵢ|xᵢ − oᵢ|², and on a lifted array's body dᵢ|bᵢⱼ − oᵢtⱼ|²; a coupling's
# conj(f[r]) ξ f[c].
_diagonalEnergy(d::Real, x::Number)::Real = d * abs2(x)
_centredEnergy(d::Real, x::Number, o::Number)::Real = d * abs2(x - o)
_liftedEnergy(d::Real, b::Number, o::Number, t::Number)::Real =
    d * abs2(b - o * t)
_couplingTerm(a::Number, ξ::Number, b::Number)::Number = conj(a) * ξ * b

# |U|ᴴ|x| for a factor group, on the host: column by column over the rows the
# group shares with x, by lazy sums that form neither |U| nor |x| (the scale
# of the rounding of the measurement Uᴴx, for `_evaluationScale`).
function _absMeasure(layout::BlockLayout, group,
                     x::AbstractVector)::Vector{<:Real}
    U = group.U
    RealT = real(promote_type(eltype(U), eltype(x)))
    z = zeros(RealT, size(U, 2))
    for (rowsU, rowsX) in _sharedRuns(layout, group.support,
                                      _allBlocks(layout)), j in axes(U, 2)
        z[j] += RealT(_sumOf(_absTerm, view(U, rowsU, j),
                             _rowView(x, rowsX)))
    end
    return z
end

# An upper bound on ‖linearTerm(q)‖ = ‖b + Σ_t D_t o_t − Σ_g U_gC_gβ_g‖ that
# forms no vector of length n, by the triangle inequality: ‖b‖ +
# Σ_t ‖d_t ∘ o_t‖ + Σ_g ‖U_g‖_F‖C_gβ_g‖, an equality group's term zero with
# its core (for the gradient's error bound in the certificates,
# src/qcqp/slotCertificates.jl).
function _linearTermBound(q::Quadratic)::Real
    RealT = real(eltype(q))
    bound = q.b === nothing ? zero(RealT) : RealT(norm(q.b))
    q.offsets === nothing ||
        (bound += sum(part -> sqrt(RealT(_sumOf(_productSquare, part.d,
                                                part.o))), q.offsets))
    q.lowRank === nothing ||
        (bound += sum(group -> group.hard ? zero(RealT) :
                               RealT(norm(group.U)) *
                               RealT(norm(multiply(group.C, group.β))),
                      q.lowRank))
    return bound
end
_productSquare(d::Real, o::Number)::Real = abs2(d * o)

# Their magnitudes, the summands of `_evaluationScale`.
_absDiagonalEnergy(d::Real, x::Number)::Real = abs(d) * abs2(x)
_absCentredEnergy(d::Real, x::Number, o::Number)::Real = abs(d) * abs2(x - o)
_absCouplingTerm(a::Number, ξ::Number, b::Number)::Real =
    abs(a) * abs(ξ) * abs(b)

# The scale of evaluate(q, x): the sum of the magnitudes of the terms it
# adds, |c| + 2Σ|bᵢ||xᵢ| + Σ|dᵢ||xᵢ − oᵢ|² + 2Σ|ξ||x_r||x_c| over the
# couplings, for each factor group 2zᵀ|Cζ| + |ζ|ᵀ|C||ζ| with ζ = Uᴴx + β and
# z = |U|ᴴ|x| + |β| (the scale of ζ's rounding), and ‖R‖Σ‖x_b‖² for the rule
# parts, with ‖R‖ their norm bound (`rulesBound`, by default
# `_rulesNormBound(q)`). To first order evaluate's rounding is a small
# multiple of ε times it, and so is the effect on q(x) of rounding the parts
# themselves (developer notes §1, "Rounding and residuals").
function _evaluationScale(q::Quadratic{T}, x::AbstractVector,
                          rulesBound = nothing)::real(T) where {T}
    # A mixed quadratic's terms read on its realification, whose magnitudes
    # bound those of its own (|Re z| + |Im z| ≥ |z|).
    isMixed(q) && return _evaluationScale(_realification(q), x, rulesBound)
    RealT = real(T)
    scale = RealT(abs(q.c))
    q.b === nothing || (scale += 2 * RealT(_sumOf(_absTerm, q.b, x)))
    if q.offsets !== nothing
        scale += sum(part -> RealT(_sumOf(_absCentredEnergy, part.d, x,
                                          part.o)), q.offsets)
    elseif q.D !== nothing
        scale += RealT(_sumOf(_absDiagonalEnergy, q.D.diag, x))
    end
    if q.couplings !== nothing
        for (ξ, rows, cols) in _couplingsOn(q)
            scale += 2 * RealT(_sumOf(_absCouplingTerm, _rowView(x, rows), ξ,
                                      _rowView(x, cols)))
        end
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group adds no terms
            ζ = _measure(q.layout, group, x) .+ group.β
            # On the host: r numbers each.
            z = _absMeasure(q.layout, group, x) .+ abs.(Array(group.β))
            scale += 2 * RealT(sum(z .* abs.(_onHost(multiply(group.C, ζ))))) +
                     RealT(_sumOf(_absTerm, ζ,
                                  multiply(abs.(group.C), abs.(ζ))))
        end
    end
    if q.rules !== nothing
        squares = sum(term -> RealT(sum(abs2, _ruleRows(x, _termRows(
                          q.layout, term)))), q.rules)
        scale += (rulesBound === nothing ? _rulesNormBound(q) : rulesBound) *
                 squares
    end
    return scale
end

# -----------------------------------------------------------------------------
# Pointwise couplings: gathers and scatters
# -----------------------------------------------------------------------------
#
# A coupling is applied as two broadcasts over gathered rows,
# out[r] += ξ V[c] and out[c] += conj(ξ) V[r], with the global indices r, c on
# the device. Indices do not repeat within one coupling, so each scatter is
# collision-free, and couplings are applied one after another, so a target
# shared by two couplings is safe.

# The couplings between blocks without rules, as (ξ, rows, cols) with the
# stored global indices of their rows and columns (index sets).
function _couplingsOn(q::Quadratic)::Union{Tuple{}, Base.Generator}
    q.couplings === nothing && return ()
    return ((x.ξ, x.globalRows, x.globalCols) for x in q.couplings
            if _isPlain(x))
end

# out += α Ξ V for a vector or matrix V, through the given couplings.
function _applyCouplings!(out::AbstractVecOrMat, couplings,
                          V::AbstractVecOrMat,
                          α::Real = true)::AbstractVecOrMat
    for (ξ, rows, cols) in couplings
        _rowView(out, rows) .+= α .* ξ .* _rowView(V, cols)
        _rowView(out, cols) .+= α .* conj.(ξ) .* _rowView(V, rows)
    end
    return out
end

_applyCouplings!(out::AbstractVecOrMat, q::Quadratic, V::AbstractVecOrMat,
                 α::Real = true)::AbstractVecOrMat =
    isMixed(q) ? _applyMixedCouplings!(out, q, V, α) :   # (src/mixed.jl)
                 _applyCouplings!(out, _couplingsOn(q), V, α)

# Σⱼ fⱼᴴΞfⱼ = 2 Re Σⱼ Σ conj(fⱼ[r]) ξ fⱼ[c] over the columns fⱼ of F (or a
# vector).
function _couplingEnergy(q::Quadratic, F::AbstractVecOrMat,
                         couplings = _couplingsOn(q))::Real
    # A mixed quadratic's couplings join coordinates, gathered from F's rows.
    isMixed(q) && (F = _gatherCoordinates(F, q.layout, nothing))
    energy = zero(real(promote_type(eltype(q), eltype(F))))
    for (ξ, rows, cols) in couplings
        energy += 2 * real(_sumOf(_couplingTerm, _rowView(F, rows), ξ,
                                  _rowView(F, cols)))
    end
    return energy
end

# A bound on ‖D + Ξ‖₂ by row sums (`_pointwiseRows`), which is max|dᵢ|
# without couplings.
_pointwiseNorm(q::Quadratic{T}) where {T} =
    (q.couplings !== nothing ? _maxAbs(_pointwiseRows(q)) :
     q.D === nothing ? zero(real(T)) : _maxAbs(q.D.diag))::real(T)

# |dᵢ| + Σ |ξ| over the couplings at i, for every row i, on q's device.
function _pointwiseRows(q::Quadratic{T})::AbstractVector{real(T)} where {T}
    # A mixed quadratic's couplings join coordinates: its realification's
    # join rows.
    isMixed(q) && return _pointwiseRows(_realification(q))
    rowSums = q.D === nothing ?
              fill!(similar(_prototype(q), real(T), q.n), 0) : abs.(q.D.diag)
    for x in something(q.couplings, ())
        _isPlain(x) || continue          # on a rule's port: with the rule
        view(rowSums, x.globalRows) .+= abs.(x.ξ)
        view(rowSums, x.globalCols) .+= abs.(x.ξ)
    end
    return rowSums
end

# The pairs of two couplings on the same blocks that hit the same entry, as
# index vectors into their values (on the host).
function _matchingPairs(x1::PointwiseCoupling,
                        x2::PointwiseCoupling)::Tuple{Vector{Int}, Vector{Int}}
    (x1.k, x1.l) == (x2.k, x2.l) || return Int[], Int[]
    position = Dict(zip(zip(x1.rows, x1.cols), eachindex(x1.rows)))
    i1, i2 = Int[], Int[]
    for (j, pair) in enumerate(zip(x2.rows, x2.cols))
        i = get(position, pair, 0)
        i == 0 && continue
        push!(i1, i)
        push!(i2, j)
    end
    return i1, i2
end

# -----------------------------------------------------------------------------
# Products and norms behind the operations
# -----------------------------------------------------------------------------

# out = (D + Ξ + UCUᴴ)·V, the product with the stored parts: the diagonal,
# the plain couplings and the factor groups, without the rule parts (whose
# terms and port couplings `_applyRules!` adds). applyA!'s body, and with the
# port couplings the coupling blocks C and Cᴴ of the Davidson methods
# (`_productWithoutRules!`, src/rules/davidson.jl).
function _applyStored!(out::AbstractVecOrMat, q::Quadratic,
                       V::AbstractVecOrMat)::AbstractVecOrMat
    if q.D !== nothing
        out .= q.D.diag .* V
    else
        fill!(out, 0)
    end
    q.couplings === nothing || _applyCouplings!(out, q, V)
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: U0UᴴV = 0
            Z = multiply(group.C, _measure(q.layout, group, V))   # C Uᴴ V
            _addFactorProduct!(out, q.layout, group, Z, true)
        end
    end
    return out
end

# Ĝ = Q̂F̂ on q's device: hMul!, once its arguments are there.
function _hMul!(Ĝ::Lifted, q::Quadratic, F̂::Lifted)::Lifted
    (size(F̂.body, 1) == q.n && size(Ĝ.body, 1) == q.n) ||
        throw(DimensionMismatch(
            "expected lifted arrays over $(q.n) variables, got " *
            "$(size(F̂.body, 1)) and $(size(Ĝ.body, 1))"))
    size(Ĝ.body, 2) == size(F̂.body, 2) || throw(DimensionMismatch(
        "Ĝ has $(size(Ĝ.body, 2)) columns; F̂ has $(size(F̂.body, 2))"))
    (Base.mightalias(Ĝ.top, F̂.top) || Base.mightalias(Ĝ.body, F̂.body)) &&
        throw(ArgumentError("Ĝ must not alias F̂"))
    t, B = F̂.top, F̂.body
    Ĝ.top .= q.c .* t
    fill!(Ĝ.body, 0)
    if q.b !== nothing
        Ĝ.top .+= conj.(multiply(B', q.b))          # bᴴbodyⱼ
        Ĝ.body .+= q.b .* transpose(t)              # b tⱼ
    end
    if q.offsets !== nothing       # [oᴴD(f − oτ); −D(f − oτ)] for f̂ = (τ, f)
        # One n × m array per part, f − oτ, weighted in place (the same
        # expression, entry by entry) for the top row's sums once the body
        # has read it.
        for part in q.offsets
            centred = B .- part.o .* transpose(t)
            Ĝ.body .-= part.d .* centred
            centred .= conj.(part.o) .* part.d .* centred
            Ĝ.top .+= vec(sum(centred; dims = 1))
        end
    elseif q.D !== nothing
        Ĝ.body .-= q.D.diag .* B
    end
    q.couplings === nothing || _applyCouplings!(Ĝ.body, q, B, -1)
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: Û0Ûᴴf̂ⱼ = 0
            # C Ûᴴf̂ⱼ, then βᴴ C Ûᴴf̂ⱼ into the top row and U C Ûᴴf̂ⱼ into
            # the body.
            W = multiply(group.C, _measurements(q.layout, group, F̂))
            if _onCoordinates(q.layout, group)    # Π: the real part on top
                Ĝ.top .-= real.(multiply(W', group.β))
            else
                Ĝ.top .-= conj.(multiply(W', group.β))
            end
            _addFactorProduct!(Ĝ.body, q.layout, group, W, -1)
        end
    end
    q.rules === nothing || _applyRules!(Ĝ.body, q, B, -1)
    return Ĝ
end

# The right-hand side b − UCβ of solve(q), formed explicitly (for the
# iterative methods and the scale of the residual only), into `rhs`; from
# `explicit`, b + Σₜ Dₜoₜ as `_explicitLinear(q)` gives it, when the caller
# has formed that already.
function _stationaryRightHandSide!(rhs::AbstractVector, q::Quadratic,
                                   explicit = missing)::AbstractVector
    if explicit === missing                   # b + Σₜ Dₜoₜ
        _explicitLinear!(rhs, q)
    else                       # the same, already formed by _explicitLinear
        explicit === nothing ? fill!(rhs, 0) : copyto!(rhs, explicit)
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: U0β = 0
            _addFactorProduct!(rhs, q.layout, group,
                               multiply(group.C, group.β), -1)
        end
    end
    return rhs
end
