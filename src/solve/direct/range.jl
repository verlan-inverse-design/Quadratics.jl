# The range by powers of two (developer notes §6, "The range by powers of
# two"): the columns of the factor groups made even, and a quadratic and its
# right-hand sides rescaled, exactly.

# q with the columns of its factor groups even, each brought to one by its own
# power of two (`_rescaled`), where one of them lies beyond 2^±p, for the p
# digits of the type, or two of them lie further apart; q itself, bit for bit,
# where none does (developer notes §6, "The range by powers of two"). What
# the methods form of columns are squares, of what a basis leaves of one too,
# down to ε of it: of even columns they stay in the type's range. And the
# rows of the small systems, whose scales are those of the columns, tell the
# one group's columns from the rounding of the other's.
function _evenColumns(q::Quadratic)::Quadratic
    q.lowRank === nothing && return q
    exponents = _columnExponents(q)
    found = Int[k for ks in exponents for k in ks if k !== nothing]
    isempty(found) && return q
    p = precision(real(eltype(q)))
    least, largest = extrema(found)
    -p <= least && largest <= p && largest - least <= p && return q
    return _rescaled(q, 0, exponents)
end

# For each factor group of q the exponents of its columns' largest entries,
# which bring them to one: nothing for a zero column.
_columnExponents(q::Quadratic)::Vector{Vector{Union{Nothing, Int}}} =
    last(_exponentsOf(AbstractArray[],
                      [group.U for group in something(q.lowRank, ())]))

# The power of two that brings q into the direct methods' range (developer
# notes §6, "The range by powers of two"): a, the quadratic solved being
# A·2⁻ᵃ (`_rescaled`), or nothing where q is within it. The methods form
# squares of A's parts (the products of a core's pivots, the certificates'
# squared norms) and the bordered system's |u|²/d, with d down to √ε (the
# default smallDiagonal) times the largest. For even columns (`_evenColumns`)
# all of these stay in the range where the squares of A's own scales do, by
# exponents: the largest entry of the pointwise part, and of each factor
# group the largest |C_ij| on columns brought to one. So q is within the
# range where these lie within 2^±(half the type's limit), as it always is
# with rule parts. Otherwise a, even, centres them, and each of those
# quantities lies within half their spread; where it is zero, q is as near
# the range as it can be. Without `light` only the largest of the scales is
# asked: what is lost of the squares of a part that is light against it is
# below the others' rounding by far.
function _rangeExponent(q::Quadratic{T}; light::Bool = true
                        )::Union{Nothing, Int} where {T}
    q.rules === nothing || return nothing
    limit = _rangeLimit(real(T)) ÷ 2
    groups = something(q.lowRank, ())
    parts = AbstractArray[x.ξ for x in something(q.couplings, ())]
    q.D === nothing || pushfirst!(parts, q.D.diag)
    pointwise, columns = _exponentsOf(parts, [group.U for group in groups])
    scales = [maximum(k for k in pointwise if k !== nothing;
                      init = typemin(Int));
              map(_coreExponent, _allOnHost([group.C for group in groups]),
                  columns)]
    filter!(>(typemin(Int)), scales)
    isempty(scales) && return nothing
    least, largest = extrema(scales)
    max(abs(largest), light ? abs(least) : 0) <= limit && return nothing
    a = 2 * fld(least + largest, 4)
    return iszero(a) ? nothing : a
end

# The exponent of the largest entry of a group's core on columns brought to
# one, those of `exponents`; typemin(Int) for none.
function _coreExponent(C::AbstractMatrix, exponents::Vector)::Int
    largest = typemin(Int)
    for j in axes(C, 2), i in axes(C, 1)
        size_, kᵢ, kⱼ = _largerPart(C[i, j]), exponents[i], exponents[j]
        (kᵢ === nothing || kⱼ === nothing || iszero(size_) ||
         !isfinite(size_)) && continue
        largest = max(largest, exponent(size_) + kᵢ + kⱼ)
    end
    return largest
end

# The exponent beyond which the quantities the direct methods form leave a
# type's range, less room for the dimensions' sums: 960 in Float64 and its
# extended type (they failed from products of 2^±520), 120 in Float32;
# BigFloat's range is beyond any data.
function _rangeLimit(::Type{RealT})::Int where {RealT<:Real}
    e = exponent(floatmax(RealT))
    return e > 2^20 ? typemax(Int) ÷ 4 : e - e ÷ 16
end

# q as A·2⁻ᵃ with the columns of its factor groups brought to one: D·2⁻ᵃ, the
# couplings' ξ·2⁻ᵃ and the linear part b·2⁻ᵃ, and with 2^kⱼ the scale of a
# group's column j (`_columnExponents`), uⱼ·2^(−kⱼ) with its core and offset
# (`_scaledCore`), whose force on x is in the other columns' offsets where
# they cannot hold it, and in the linear part where the core does not reach.
# x⊛ and the eigenvectors are as they were and the eigenvalues divided by 2ᵃ:
# exact, for entries that stay normal, with q's structures, but for such a
# force, which the constant is not kept up with either. (Each entry
# x·2⁻ᵉ by `_atScale`, as a product with 2⁻ᵉ would overflow where the scales
# of U and C lie far apart; each column by its own, since those of one group
# may lie as far apart, and the lighter one's squares would underflow at the
# heavier one's.)
function _rescaled(q::Quadratic{T}, a::Integer,
                   exponents::Vector = _columnExponents(q)
                   )::Quadratic{T} where {T}
    scaled(x)::AbstractArray = iszero(a) ? x : _atScale.(x, a)
    groups, b = q.lowRank, q.b === nothing ? nothing : scaled(q.b)
    if groups !== nothing
        cores = map(_scaledCore, _allOnHost([group.C for group in groups]),
                    _allOnHost([group.β for group in groups]), exponents,
                    fill(a, length(groups)), [group.hard for group in groups])
        groups = map(groups, exponents, cores) do group, k, (; C, β)
            row = _deviceRow(group.U, something.(k, 0))
            _groupLike(eltype(group), group, _atScale.(group.U, row),
                       _onDeviceOf(group.U, β), _onDeviceOf(group.U, C),
                       group.support)
        end
        for (group, (; force)) in zip(groups, cores)
            force === nothing && continue
            b = b === nothing ? fill!(similar(_prototype(q), T, q.n), 0) :
                                copy(b)
            _addFactorProduct!(b, q.layout, group,
                               _onDeviceOf(group.U, force), -1)
        end
    end
    couplings = q.couplings === nothing ? nothing :
                [_coupling(x.k, x.l, x.rows, x.cols, scaled(x.ξ),
                           x.globalRows, x.globalCols, x.ports)
                 for x in q.couplings]
    offsets = q.offsets === nothing ? nothing :
              [OffsetDiagonal(scaled(part.d), copy(part.o), part.support)
               for part in q.offsets]
    return Quadratic{T}(q, _atScale(q.c, a), b,
                        q.D === nothing ? nothing : Diagonal(scaled(q.D.diag)),
                        groups, couplings, offsets, q.rules)
end

# A group's core and offsets, on the host, for its columns uⱼ·2^(−kⱼ) in
# A·2⁻ᵃ: Cᵢⱼ·2^(kᵢ + kⱼ − a) and βⱼ·2^(−kⱼ), k nothing for a zero column, whose
# core is left out. An offset's force on x, ΣᵢuᵢCᵢⱼβⱼ, would be lost there
# where the type cannot hold one of the two, the core below its normal numbers
# or the offset above its largest, and with a zero column: it goes into the
# other columns' offsets (`_offsetsFor`), and `force` has what the core does
# not reach of it, by its coefficients on the scaled columns (nothing for
# none, as for the offset of a column without a core, or an equality's,
# `hard`).
function _scaledCore(C::AbstractMatrix{T}, β::AbstractVector{T}, k::Vector,
                     a::Integer, hard::Bool)::NamedTuple where {T}
    columns = eachindex(β)
    core = T[k[i] === nothing || k[j] === nothing ? zero(T) :
             _atScale(C[i, j], a - k[i] - k[j]) for i in columns, j in columns]
    offsets = T[_atScale(β[j], something(k[j], 0)) for j in columns]
    least = floatmin(real(T)) / eps(real(T))
    held(j)::Bool = k[j] !== nothing && isfinite(offsets[j]) &&
                    maximum(_largerPart, view(core, :, j)) >= least
    lost = [j for j in columns if !hard && !iszero(β[j]) && !held(j)]
    isempty(lost) && return (; C = core, β = offsets, force = nothing)
    offsets[lost] .= 0
    force = T[k[i] === nothing ? zero(T) :
              sum(j -> _scaledProduct(C[i, j], β[j], a - k[i]), lost)
              for i in columns]
    others, force = _offsetsFor(core, force)
    return (; C = core, β = offsets .+ others, force)
end

# The offsets Δβ of a group's columns that have the force c with its core C,
# and what C does not reach of it, ρ, or nothing for none: c = CΔβ + ρ. Of
# each component of C that c reaches, QΛQᴴ with c = Qz + ρ
# (`_pivotedFactor`), the least with QᴴΔβ = z/Λ, or none beyond the range.
function _offsetsFor(C::Matrix{T}, c::Vector{T}
                     )::Tuple{Vector{T}, Union{Nothing, Vector{T}}} where {T}
    Δβ, ρ = zeros(T, length(c)), copy(c)
    for K in _coreComponents(C)
        all(iszero, view(c, K)) && continue
        Λ, Q, z, left = _pivotedFactor(C[K, K], c[K], 100 * eps(real(T)))
        isempty(Λ) && continue
        found = multiply(Q, choleskySolve(multiply(Q', Q), z ./ Λ))
        all(isfinite, found) || continue
        Δβ[K], ρ[K] = found, left
    end
    return Δβ, any(!iszero, ρ) ? ρ : nothing
end

# xy·2⁻ᵉ, where neither xy nor the scaled factors need be in the range.
function _scaledProduct(x::T, y::T, e::Integer)::T where {T<:Number}
    (iszero(x) || iszero(y) || !isfinite(x) || !isfinite(y)) && return x * y
    eˣ, eʸ = exponent(_largerPart(x)), exponent(_largerPart(y))
    return _atScale(_atScale(x, eˣ) * _atScale(y, eʸ), e - eˣ - eʸ)
end

# A check's method for the quadratic rescaled by 2⁻ᵃ: `InertiaCount`'s
# shift scaled with it, the only option that is not relative.
_rescaled(method::EigenMethod, ::Integer)::EigenMethod = method
_rescaled(method::InertiaCount, a::Integer)::InertiaCount =
    _withFields(method; above = ldexp(method.above, -a))

# An eigenvalue result of the quadratic rescaled by 2⁻ᵃ, in q's scale.
_unscaled(r::EigenResult, a::Integer)::EigenResult =
    _withFields(r; λ = r.λ === nothing ? nothing : ldexp(r.λ, a),
                bracket = ldexp.(r.bracket, a))

# Right-hand sides for the quadratic rescaled by 2⁻ᵃ: W·2⁻ᵃ, a copy (nothing
# for none, and W itself for a = 0).
_rescaledRightHandSide(W::AbstractVecOrMat, a::Integer)::AbstractVecOrMat =
    iszero(a) ? W : _atScale.(W, a)
_rescaledRightHandSide(::Nothing, a::Integer)::Nothing = nothing

# The power of two at or below a positive magnitude; one for zero and for
# values that are not finite.
(_powerOfTwo(x::RealT)::RealT) where {RealT<:Real} =
    x > 0 && isfinite(x) ? ldexp(one(RealT), exponent(x)) : one(RealT)
