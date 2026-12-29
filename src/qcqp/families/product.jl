# The product and the definition families (developer notes §10): underlying
# constraints (sᵀx − aᵢ)(tᵀx − …) by rows of two sides, and the definitions
# yᵢ = xᵢ(wᵀx) of a lift's variables, with their functions.

"""
    ProductFamily(s, t, a, α; label, into = nothing, weights = nothing,
                  blockSizes = nothing, written = nothing)
    ProductFamily{T}(s, t, a, α; label, into = nothing, weights = nothing,
                     blockSizes = nothing, written = nothing)

The family of constraints each a coordinate's affine form times one fixed
affine form of the family's variable x,

    qᵢ(x) = Re[conj(sᵢwᵢ + tᵢ)(aᴴx + α)],   i = 1, …, n,

where w = x by default: one block of n coordinates. With `blockSizes` the
variable has blocks of those sizes, and the coordinates w are those of the
`written` blocks (consecutive ones, all by default) while the fixed side
spans every block: `a` has the length of x, and `s` and `t` that of the
written blocks. Level two of subset sum's pivots yⁱⱼ(yⁱₖ − xₖ) = 0, for
example, are written on yⁱ with the fixed side on x and yⁱ: `blockSizes =
[n, n]` and `written = [2]`.

The representative for a real vector r is Σᵢ rᵢqᵢ = Re[conj(uᴴx + β)(aᴴx + α)]
with the written side u = r ∘ conj(s) on the written rows (zero elsewhere)
and β = rᵀt, built as `LowRank([((u, β), (a, α))]; weights = [-1])`: rank 2
on every block, the update writing one column of U (the first) and one
offset, `weights` setting the first r (all ones by default). The combine
rule forms that column and its offset from λ times the representative's and
ν times the compressed constraint's, and copies the fixed side (a, α), the
family's fixed column, and the core. Its point errors are E[i, 1] = qᵢ(x)
and E[i, 1 + k] = Re[conj(sᵢyₖᵢ)(aᴴyₖ)], yₖᵢ the field's entry at wᵢ.
Families with equal fixed sides share one column in an evaluation slot.

The interval families of subset sum (`subsetSum.tex`, level one), for
example, are (s, t, a, α) = (1, 0, 1, −l), (1, 0, −1, u), (−1, 1, 1, −l) and
(−1, 1, −1, u): xᵢ(1ᵀx − l) ≥ 0, xᵢ(u − 1ᵀx) ≥ 0, (1 − xᵢ)(1ᵀx − l) ≥ 0 and
(1 − xᵢ)(u − 1ᵀx) ≥ 0. The element type T and `{T}` work as for
[`DiagonalFamily`](@ref).
"""
ProductFamily

function (::Type{ProductFamily{T}})(s::AbstractVector, t::AbstractVector,
                                    a::AbstractVector, α::Number;
                                    label::Symbol, into = nothing,
                                    weights = nothing, blockSizes = nothing,
                                    written = nothing
                                    )::ConstraintFamily where {T}
    n = length(s)
    length(t) == n || throw(DimensionMismatch(
        "s and t have lengths $(length(s)) and $(length(t)); they must " *
        "match"))
    sizes = blockSizes === nothing ? [length(a)] : collect(Int, blockSizes)
    rows = _writtenRows(sizes, written)
    length(a) == sum(sizes) || throw(DimensionMismatch(
        "a has length $(length(a)); the blocks hold $(sum(sizes))"))
    length(rows) == n || throw(DimensionMismatch(
        "s, t and a have lengths $(length(s)), $(length(t)) and " *
        "$(length(a)); s and t must have the length of the written " *
        "blocks, $(length(rows))"))
    s, t, a, α = _inPrecision(T, s), _inPrecision(T, t), _inPrecision(T, a),
                 _inPrecision(T, α)                             # copies
    r = _familyWeights(weights, n, s, real(T))
    u = fill!(similar(a, T, length(a)), 0)
    view(u, rows) .= r .* conj.(s)
    representative = Quadratic{T}(length(a); blockSizes, lowRank = LowRank{T}(
        [((u, sum(r .* t)), (a, α))]; weights = [-1]))
    return _newFamily(representative, _ProductUpdate(s, t, rows),
                      _ProductCombine(), _ProductErrors(s, t, a, α, rows), n,
                      label, into, [2])
end

function (::Type{ProductFamily})(s::AbstractVector, t::AbstractVector,
                                 a::AbstractVector, α::Number;
                                 weights = nothing,
                                 options...)::ConstraintFamily
    T = float(promote_type(eltype(s), eltype(t), eltype(a), typeof(α),
                           weights === nothing ? Bool : eltype(weights)))
    return ProductFamily{T}(s, t, a, α; weights, options...)
end

"""
    DefinitionFamily(w; blockSizes = nothing, label = :equality,
                     into = nothing, weights = nothing)
    DefinitionFamily{T}(w; …)

The definition of the variable field of a lift along the real direction w,
y = x(wᵀx), as a family of one constraint per coordinate of x,

    qᵢ(x, y) = yᵢ − xᵢ(wᵀx),   i = 1, …, n,

on x's blocks followed by their copies, the blocks of y (`blockSizes` gives
x's; one block by default). In a lift's moment it says that the column of
w, (wᵀx, y), is the moment's matrix applied to w (developer notes §10,
"Lifted copies").

The representative for a real vector r is Σᵢ rᵢqᵢ: the linear part r/2 on
y and a rank-2 factor group on x, the product −(rᵀx)(wᵀx), whose written
column is r and whose fixed column is w; `weights` sets the first r (ones
by default). Its point errors are E[i, 1] = qᵢ(x, y) and, for a field
(ξ, η) of the moment, E[i, 1 + k] = −ξᵢ(wᵀξ); its pairings, their
derivatives and gradient norms have closed forms. The element type T and
`{T}` work as for [`LiftedFamily`](@ref), and `family isa
DefinitionFamily` tests for the structure.

**The complex lift.** With a complex element type T, a complex w's or
`{T}`'s, the family is the definition of the complex lift's field,
y = x(xᴴw) on complex blocks, qᵢ(x, y) = yᵢ − xᵢ(xᴴw), whose real and
imaginary parts are two constraints: 2n of them, the real parts first. Its
representative for r ∈ ℝ²ⁿ is Re Σᵢ conj(ρᵢ)qᵢ with
ρ = r[1:n] + i·r[n+1:2n], a complex quadratic: the linear part ρ/2 on y and
the product −Re((ρᴴx)(xᴴw)), a complex group of rank two on x whose written
column is ρ and whose fixed column is w. Its point errors are the real and
imaginary parts of qᵢ(x, y) and of −ξᵢ(ξᴴw) for a field (ξ, η).
"""
DefinitionFamily

function (::Type{DefinitionFamily{T}})(w::AbstractVector;
                                       blockSizes = nothing,
                                       label::Symbol = :equality,
                                       into = nothing, weights = nothing
                                       )::ConstraintFamily where {T}
    complex = T <: Complex
    nx = length(w)
    nx >= 1 || throw(ArgumentError("a direction has at least one entry"))
    complex || all(isreal, w) || throw(ArgumentError(
        "the direction of a family of definitions of a real lift is real " *
        "(a complex element type defines the complex lift's field)"))
    sizes = blockSizes === nothing ? [nx] : collect(Int, blockSizes)
    sum(sizes) == nx || throw(DimensionMismatch(
        "the direction has length $nx; the blocks of x hold $(sum(sizes))"))
    w = complex ? T.(w) : _inPrecision(T, real.(w))             # a copy
    count = complex ? 2nx : nx
    r = _familyWeights(weights, count, w, real(T))
    # ρ = r[1:n] + i·r[n+1:2n] for the complex lift, and r otherwise.
    ρ = complex ? Base.complex.(view(r, 1:nx), view(r, nx+1:2nx)) : r
    b = fill!(similar(w, T, 2nx), 0)
    view(b, nx+1:2nx) .= ρ ./ 2
    U = similar(w, T, nx, 2)
    view(U, :, 1) .= ρ
    view(U, :, 2) .= w
    C = _movedTo(w, T[0 1; 1 0] ./ 2)
    group = LowRank{T}(U, fill!(similar(w, T, 2), 0), C;
                       support = collect(1:length(sizes)))
    # (The parts as given, which the update writes: no square is completed.)
    representative = Quadratic{T}(2nx; b, lowRank = group,
                                  blockSizes = [sizes; sizes],
                                  completeSquares = false)
    return _newFamily(representative, _DefinitionUpdate(nx, complex),
                      _DefinitionCombine(), _DefinitionErrors(w, complex),
                      count, label, into, [2])
end

function (::Type{DefinitionFamily})(w::AbstractVector; weights = nothing,
                                    options...)::ConstraintFamily
    T = float(promote_type(eltype(w),
                           weights === nothing ? Bool : real(eltype(weights))))
    return DefinitionFamily{T}(w; weights, options...)
end

# ProductFamily: column 1 of the representative's group and its offset are
# written; column 2, the fixed side (a, α), and the core never are.
function (update::_ProductUpdate)(R::Quadratic, r::AbstractVector)::Quadratic
    group = only(R.lowRank)
    # The other rows of the column stay zero.
    view(group.U, update.rows, 1) .= r .* conj.(update.s)
    fill!(view(group.β, 1:1), sum(r .* update.t))
    return R
end

function (::_ProductCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                             Q::Quadratic)::Quadratic
    target, representative, compressed =
        only(T.lowRank), only(R.lowRank), only(Q.lowRank)
    view(target.U, :, 1) .= λ .* view(representative.U, :, 1) .+
                            ν .* view(compressed.U, :, 1)
    view(target.β, 1:1) .= λ .* view(representative.β, 1:1) .+
                           ν .* view(compressed.β, 1:1)
    # The fixed side and the core, copied, never rounded.
    view(target.U, :, 2) .= view(representative.U, :, 2)
    view(target.β, 2:2) .= view(representative.β, 2:2)
    target.C .= representative.C
    T.c = λ * R.c + ν * Q.c
    return T
end

function (errors::_ProductErrors)(E::AbstractMatrix, x::AbstractVector,
                                  Y::AbstractMatrix)::AbstractMatrix
    (; s, t, a, α, rows) = errors
    # The fixed side's values as sums of broadcasts (developer notes §9):
    # nothing of size n (or n × K) is formed for them on a device.
    fixedSide = _sumOf(_innerTerm, a, x) + α             # aᴴx + α
    view(E, :, 1) .= real.(conj.(s .* view(x, rows) .+ t) .* fixedSide)
    if size(Y, 2) > 0
        fixedSides = _columnSums(_innerTerm, a, Y)       # aᴴyₖ, 1 × K
        view(E, :, 2:size(E, 2)) .= real.(conj.(s .* view(Y, rows, :)) .*
                                          fixedSides)
    end
    return E
end

# DefinitionFamily: the representative for r is Σᵢ rᵢ(yᵢ − xᵢ(wᵀx)), the
# linear part r/2 on y and the written column r of the group on x; for the
# complex lift Re Σᵢ conj(ρᵢ)(yᵢ − xᵢ(xᴴw)), the same with
# ρ = r[1:n] + i·r[n+1:2n] in r's place.
function (update::_DefinitionUpdate)(R::Quadratic,
                                     r::AbstractVector)::Quadratic
    nx = update.nx
    if update.complex
        ρ = complex.(view(r, 1:nx), view(r, nx+1:2nx))
        view(R.b, nx+1:2nx) .= ρ ./ 2
        view(only(R.lowRank).U, :, 1) .= ρ
        return R
    end
    view(R.b, nx+1:2nx) .= r ./ 2
    view(only(R.lowRank).U, :, 1) .= r
    return R
end

function (::_DefinitionCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                                Q::Quadratic)::Quadratic
    target, representative, compressed =
        only(T.lowRank), only(R.lowRank), only(Q.lowRank)
    T.c = λ * R.c + ν * Q.c
    T.b .= λ .* R.b .+ ν .* Q.b
    view(target.U, :, 1) .= λ .* view(representative.U, :, 1) .+
                            ν .* view(compressed.U, :, 1)
    # The direction and the core, copied, never rounded.
    view(target.U, :, 2) .= view(representative.U, :, 2)
    target.β .= representative.β
    target.C .= representative.C
    return T
end

# The complex lift's: the real parts of yᵢ − xᵢ(xᴴw) and of −ξᵢ(ξᴴw) in the
# rows 1:n, the imaginary parts in the rows n+1:2n.
function (errors::_DefinitionErrors)(E::AbstractMatrix, x::AbstractVector,
                                     Y::AbstractMatrix)::AbstractMatrix
    w = errors.w
    nx = length(w)
    if errors.complex
        re, im = 1:nx, nx+1:2nx
        ξ, η = view(x, 1:nx), view(x, nx+1:2nx)
        t = _sumOf(_innerTerm, ξ, w)                     # xᴴw
        view(E, re, 1) .= real.(η .- ξ .* t)
        view(E, im, 1) .= imag.(η .- ξ .* t)
        if size(Y, 2) > 0
            Ξ = view(Y, 1:nx, :)
            ts = _columnSums(_innerTerm, Ξ, w)           # ξₖᴴw, 1 × K
            view(E, re, 2:size(E, 2)) .= .-real.(Ξ .* ts)
            view(E, im, 2:size(E, 2)) .= .-imag.(Ξ .* ts)
        end
        return E
    end
    t = _sumOf(_innerTerm, w, view(x, 1:nx))             # wᵀx
    view(E, :, 1) .= real.(view(x, nx+1:2nx) .-
                           conj.(view(x, 1:nx)) .* t)
    if size(Y, 2) > 0
        ts = _columnSums(_innerTerm, w, view(Y, 1:nx, :))
        view(E, :, 2:size(E, 2)) .= .-real.(conj.(view(Y, 1:nx, :)) .* ts)
    end
    return E
end
