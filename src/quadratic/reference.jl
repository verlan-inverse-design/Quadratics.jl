# The trace inner product of two quadratics and a quadratic's dense
# homogeneous matrix (developer notes §2): the forms that go through every
# stored part, for references and for the Gram matrices of a Lagrangian's
# terms.

# -----------------------------------------------------------------------------
# Trace inner product
# -----------------------------------------------------------------------------

"""
    traceInner(q1, q2)

The trace inner product `Tr(Q̂₁Q̂₂)` of the homogeneous matrices, for
quadratics on the same layout. With `Q̂ = H − ÛCÛᴴ`, `H = [c bᴴ; b −D − Ξ]`:

- `Tr(H₁H₂) = c₁c₂ + 2 Re(b₁ᴴb₂) + Tr(D₁D₂) + 2 Re Σ conj(ξ¹)ξ²`, in closed
  form, the last sum over the coupled entries present in both (matched on the
  host; Ξ has no diagonal, so Tr(DΞ) = 0);
- a term with a factored side reduces to pairings, `Tr(Q̂ ÛCÛᴴ) = Tr(C ÛᴴQ̂Û)`,
  one factor group at a time, through the product [`hMul!`](@ref) with its
  lifted factor on every block (zero outside the group's support).

Unlike the pairing with a moment matrix, it depends on the coordinates: a
change of variables `x̂ = Tẑ` preserves it only for unitary `T` (developer
notes §2). A quadratic with rule parts throws [`RuleUnsupportedError`](@ref):
the products would need entries of the rules' operators, which a rule does
not provide, and the inner product is not estimated.
"""
function traceInner(q1::Quadratic, q2::Quadratic)::Real
    _checkRules(q1, "traceInner")
    _checkRules(q2, "traceInner")
    (q1.rules === nothing && q2.rules === nothing) || throw(
        RuleUnsupportedError("traceInner",
            "the trace inner product of a quadratic with rule parts needs " *
            "entries of the rules' operators, which rules do not provide"))
    # Mixed quadratics: that of their homogeneous matrices on the rows, for
    # two of the same fields (a pure complex quadratic pairs with a mixed one
    # as realified(q)).
    if isMixed(q1) || isMixed(q2)
        (isMixed(q1) && isMixed(q2) && q1.layout == q2.layout) ||
            throw(DimensionMismatch(
                "the quadratics have the layouts $(_fieldLayout(q1)) and " *
                "$(_fieldLayout(q2)); the trace inner product of a mixed " *
                "quadratic is with one of the same blocks and fields (a " *
                "pure complex one as realified(q))"))
        return traceInner(_realification(q1), _realification(q2))
    end
    q1.n == q2.n || throw(DimensionMismatch(
        "the quadratics have dimensions $(q1.n) and $(q2.n)"))
    q1.layout == q2.layout || throw(DimensionMismatch(
        "the quadratics have block sizes $(q1.layout.sizes) and " *
        "$(q2.layout.sizes)"))
    q2 = _matchDevice(_deviceArray(q1), q2, "traceInner", "q2", "q1")
    # Tr(H₁H₂), with the offsets in the border.
    value = _explicitConstant(q1) * _explicitConstant(q2)
    b1, b2 = _explicitLinear(q1), _explicitLinear(q2)
    if b1 !== nothing && b2 !== nothing
        value += 2 * real(innerProduct(b1, b2))
    end
    if q1.D !== nothing && q2.D !== nothing
        value += sum(q1.D.diag .* q2.D.diag)
    end
    # Tr(Ξ₁Ξ₂) over the entries present in both.
    if q1.couplings !== nothing && q2.couplings !== nothing
        onBlocks = Dict{Tuple{Int, Int}, Vector{Int}}()   # q2's, by blocks
        for (j, x2) in enumerate(q2.couplings)
            push!(get!(onBlocks, (x2.k, x2.l), Int[]), j)
        end
        for x1 in q1.couplings, j in get(onBlocks, (x1.k, x1.l), ())
            x2 = q2.couplings[j]
            i1, i2 = _matchingPairs(x1, x2)
            isempty(i1) && continue
            value += 2 * real(sum(conj.(x1.ξ[_onDeviceOf(x1.ξ, i1)]) .*
                                  x2.ξ[_onDeviceOf(x2.ξ, i2)]))
        end
    end
    if q1.lowRank !== nothing          # Tr(L₁H₂) = −Σ_g Tr(C_g Û_gᴴH₂Û_g)
        explicit = _explicitPart(q2)
        for group in q1.lowRank
            group.hard && continue        # an equality group: Tr(0·G) = 0
            G = _gram(explicit, _flatFactor(q1.layout, group))
            value -= real(_traceProduct(group.C, G))
        end
    end
    if q2.lowRank !== nothing          # Tr(Q̂₁L₂) = −Σ_h Tr(C_h Û_hᴴQ̂₁Û_h)
        for group in q2.lowRank
            group.hard && continue        # an equality group: Tr(0·G) = 0
            G = _gram(q1, _flatFactor(q2.layout, group))
            value -= real(_traceProduct(group.C, G))
        end
    end
    return value
end

"""
    homogeneousMatrix(q)

The dense (n+1) × (n+1) matrix `Q̂`, on the quadratic's device. For tests and
small examples only: forming it expands the factored part, which loses the
precision that the factored storage keeps.
"""
function homogeneousMatrix(q::Quadratic{T})::AbstractMatrix{T} where {T}
    _checkRules(q, "homogeneousMatrix")
    isMixed(q) && return homogeneousMatrix(_realification(q))   # on the rows
    n = q.n
    Q = similar(_prototype(q), T, n + 1, n + 1)
    fill!(Q, 0)
    # The explicit part expanded: c − Σ_t o_tᴴD_t o_t, and b + Σ_t D_t o_t in
    # the border.
    fill!(view(Q, 1:1, 1:1), _explicitConstant(q))
    if q.b !== nothing || q.offsets !== nothing
        border = _explicitLinear!(view(Q, 2:n+1, 1), q)
        view(Q, 1, 2:n+1) .= conj.(border)
    end
    if q.D !== nothing
        view(Q, (n+3):(n+2):(n+1)^2) .-= q.D.diag      # entries (i+1, i+1)
    end
    if q.couplings !== nothing           # entries (r+1, c+1) and (c+1, r+1)
        for x in q.couplings
            _isPlain(x) || continue          # on a rule's port: with the rule
            view(Q, 1 .+ x.globalRows .+ (n + 1) .* x.globalCols) .-= x.ξ
            view(Q, 1 .+ x.globalCols .+ (n + 1) .* x.globalRows) .-=
                conj.(x.ξ)
        end
    end
    if q.lowRank !== nothing
        for group in q.lowRank
            group.hard && continue        # an equality group: Û0Ûᴴ = 0
            rows = size(group.U, 1)
            Û = similar(group.U, T, rows + 1, _rank(group))
            view(Û, 1, :) .= conj.(group.β)
            view(Û, 2:rows+1, :) .= group.U
            M = multiply(multiply(Û, group.C), Û')
            if rows == n                  # every block: the whole matrix
                Q .-= M
            else                          # the top row and the support's rows
                indices = vcat(1, 1 .+ _globalRows(q.layout, group.support))
                view(Q, indices, indices) .-= M
            end
        end
    end
    q.rules === nothing || _subtractDenseRules!(Q, q)
    return Q
end

# F̂ᴴQ̂F̂ through the product, for a lifted array over the flat x.
function _gram(q::Quadratic, F̂::Lifted)::AbstractMatrix
    Ĝ = _hMul!(similar(F̂, promote_type(eltype(q), eltype(F̂))), q, F̂)
    return conj.(F̂.top) .* transpose(Ĝ.top) .+ multiply(F̂.body', Ĝ.body)
end

# The explicit part H = [c bᴴ; b −D − Ξ] of q as a quadratic: q without its
# factored part, on q's arrays (the trace inner product's).
(_explicitPart(q::Quadratic{T})::Quadratic{T}) where {T} =
    Quadratic{T}(q, q.c, q.b, q.D, nothing, q.couplings, q.offsets, q.rules)

# The lifted factor Û = [βᴴ; U] of a group over the flat x, zero on the
# blocks outside its support (the group's own arrays where it is on every
# block).
function _flatFactor(layout::BlockLayout, group::LowRank)::Lifted
    Û = liftedFactor(group)
    n = _dimension(layout)
    runs = _sharedRuns(layout, group.support, _allBlocks(layout))
    _coversAll(runs, axes(group.U, 1), 1:n) && return Û
    body = fill!(similar(group.U, n, size(group.U, 2)), 0)
    for (rowsU, rowsX) in runs
        view(body, rowsX, :) .= view(group.U, rowsU, :)
    end
    return Lifted(Û.top, body)
end
