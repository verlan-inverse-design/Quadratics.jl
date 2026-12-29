# The count of a composition with a border (developer notes §6, "The
# border"): the chunks' blocks of the arrow, formed and bounded as every
# bordered matrix is, and the terms that eliminating them takes off the
# border's block, in the working precision and again in the extended type.

# -----------------------------------------------------------------------------
# The count of the composition
# -----------------------------------------------------------------------------
#
# The whole quadratic's bordered matrix at σ, over the chunks' small sets and
# columns and the border's, has the shape of an arrow: a chunk's block B_c
# meets the border's alone. With the border's columns on it, Z_c in its factor
# basis, the chunk's part is
#
#     K_c = [ B_c   G_c ]     G_c = [ Z_c,S ; −U_S̄ᴴ(D_S̄ − σ)⁻¹Z_c,S̄ ],
#           [ G_cᴴ −P_c ],    P_c = Z_c,S̄ᴴ(D_S̄ − σ)⁻¹Z_c,S̄,
#
# which is the bordered matrix of the chunk with Z_c among its columns, as
# columns that add nothing to A_c (Λ = ∞, as an equality's are). So it is
# formed and bounded as every bordered matrix is ("The bordered matrix's
# formation", src/solve/formation.jl), and i₋ of the whole is the chunks'
# i₋(B_c) and that of the border's block, less the terms P_c + G_cᴴB_c⁻¹G_c
# that eliminating the chunks takes off it (`_eliminated`). X_c, from which
# the solves form the same terms, does not enter: what a solve loses its own
# result need not show. Where the working precision leaves the count open,
# the border's block is formed again in the extended type and the terms are
# taken in it by the chunks' factors as they are (`_eliminatedAgain`).

# A chunk's block of the arrow, for the border's `columns` it meets, in the
# scaling of the chunk's `system` and the border's: K_c as the working
# precision formed it, on the host, B_c's N rows first; its place `at` in the
# border's matrix, its pieces (`_Formation`) and its scaling; what takes
# i₋(B_c) to the chunk's count; and the chunk eliminated (`_eliminated`). Of a
# chunk that the border does not reach, its count.
function _arrowBlock(part::NamedTuple, columns, border::_BorderedSystem
                     )::Union{_Count, NamedTuple}
    part.X === nothing && return part.count
    (; compressed, system) = part.structure
    (; Z, G, P, workspace) = part.columns
    (; σ, small, S, dS) = system.formation
    at = length(border.S) .+ columns
    N, r = size(system.B, 1), size(Z, 2)
    e, f = system.equilibration, border.equilibration[at]
    K = zeros(promote_type(eltype(system.B), eltype(G), eltype(P)), N + r,
              N + r)
    K[1:N, 1:N] .= system.B
    K[1:N, N+1:N+r] .= e .* G .* transpose(f)
    K[N+1:N+r, 1:N] .= view(K, 1:N, N+1:N+r)'
    K[N+1:N+r, N+1:N+r] .= .-f .* (P .+ P') .* transpose(f) ./ 2
    formation = _formation(_withHardColumns(compressed, Z), σ, small, S, dS,
                           nothing, workspace)
    block = (; K, N, at, formation, equilibration = [e; f],
             offset = _countOffset(compressed, system))
    return merge(block, _eliminated(_formedIn(block, false)..., N))
end

# A compressed structure with the columns Z (on all of its coordinates) after
# its own, of Λ = ∞: what `_formation` and its bounds read of one.
function _withHardColumns(compressed::_Compressed,
                          Z::AbstractMatrix)::_Compressed
    (; layout, d, prototype, groups, pairs, Λhost, normA, dMax) = compressed
    p, r, g = length(Λhost), size(Z, 2), length(groups) + 1
    added = _CompressedGroup(collect(_allBlocks(layout)), Z, nothing,
                             p+1:p+r)
    return _Compressed(
        layout, d, similar(Z, promote_type(eltype(prototype), eltype(Z)),
                           length(d), 0),
        [groups; added], [pairs; [(h, g) for h in 1:g]], nothing,
        [Λhost; fill(eltype(Λhost)(Inf), r)], nothing, normA, dMax, nothing)
end

# A block of the arrow with the bound of its rounding (`_formationBound`): as
# the working precision formed it, or formed again in the `extended` type.
function _formedIn((; K, formation, equilibration)::NamedTuple,
                   extended::Bool)::Tuple{Matrix, Function}
    rows = collect(axes(K, 1))
    T = extended ? _extendedType(eltype(K)) : eltype(K)
    return extended ? _formedAgain(formation, equilibration, rows, T) : K,
           _formationBound(formation, equilibration, rows, T)
end

# The count of A − σ from the arrow (above): the chunks' counts, and i₋ of
# what they leave of the border's block, `own`, which is off by its formation,
# the chunks' terms and the rounding of their sum (`_countWithin`). All of it
# as the working precision has it, or in the `extended` type. Where a chunk's
# own block is not certified there is no term to take off, and the border's
# rows may be any of the count (Cauchy's interlacing).
function _arrowCount(border::_Border, system::_BorderedSystem,
                     own::NamedTuple, arrow::Vector, quadratics,
                     plan::BlockPlan, extended::Bool)::_Count
    B, within = _formedIn(own, extended)
    B = copy(B)
    magnitudes = abs.(B)
    total, open = _Count(0, 0, 0, Int(extended)), false
    terms = Tuple{Vector{Int}, Function}[]
    for (c, block) in enumerate(arrow)
        chunk, Q = plan.chunks[c], quadratics[c]
        count = block isa _Count ? block :
                _offsetCount(block.negative, block.offset)
        total += _realDimension(chunk, Q) * count
        block isa _Count && continue
        open |= block.term === nothing
        open && continue
        (; at) = block
        view(B, at, at) .-= _asBorder(chunk, Q, block.term)
        view(magnitudes, at, at) .+= abs.(block.term)
        push!(terms, (at, block.bound))
    end
    rounding = (length(terms) + 2) * eps(eltype(magnitudes))
    function withinAll(z::AbstractVector)::Vector
        x = within(z) .+ rounding .* (magnitudes * z)
        for (at, bound) in terms
            x[at] .+= bound(z[at])
        end
        return x
    end
    count = open ? _Count(0, 0, size(B, 1)) : _countWithin(B, withinAll)
    return total + _offsetCount(count, _countOffset(border.compressed, system))
end

# The count again in the extended type, the chunks' terms in tasks
# (`_eliminatedAgain`); and whether a block of the arrow goes that way.
_arrowCountAgain(border::_Border, system::_BorderedSystem, own::NamedTuple,
                 arrow::Vector, quadratics, plan::BlockPlan)::_Count =
    _arrowCount(border, system, own,
                _inRuns(c -> _eliminatedAgain(arrow[c]), plan), quadratics,
                plan, true)
_goesAgain(block::Union{_Count, NamedTuple})::Bool =
    block isa _Count || block.term !== nothing ||
    size(block.K, 1) <= _REFORMED_ORDER

# A chunk eliminated from the arrow, from its block K = [B G; Gᴴ −P], B of
# order N, which lies within E of its pieces' own, K* (`within`, z ↦ Ez for
# z ≥ 0): i₋(B*), `negative`; the `term` P + GᴴB⁻¹G that it takes off the
# border's block; and `bound`, z ↦ what the term may differ by from K*'s,
# times z ≥ 0. With W what B's factorization solves for B⁻¹G and V = [−W; I],
# the term is −VᴴKV, since for K* and any W at all
#
#     −VᴴK*V = P* + G*ᴴB*⁻¹G* − ρᴴB*⁻¹ρ,     ρ = G* − B*W,
#
# where the solve's own error counts in its square alone (`_takenOff`). Where
# B's inertia is not certified, its bounds and no term. `V` and the `inverse`
# with its bound (`_certifiedInverse`) are what the term is taken again by.
function _eliminated(K::Matrix{T}, within, N::Int)::NamedTuple where {T}
    own, r = 1:N, size(K, 1) - N
    V = [zeros(T, N, r); Matrix{T}(I, r, r)]
    negative, inverse = _Count(0), nothing
    if N > 0
        B = K[own, own]
        F = _factorLBLt(B)
        formation(z::AbstractVector)::Vector =
            within([z; zeros(eltype(z), r)])[own]
        inverse = _certifiedInverse(B, F, formation)
        inverse === nothing &&
            return (; negative = _Count(F.inertia[2],
                                        _inertiaBounds(B, F; formation)...),
                    term = nothing, bound = nothing, V, inverse)
        negative = _Count(F.inertia[2])
        V[own, :] .= .-inverse.times(K[own, N+1:N+r])
    end
    a, b = _formationUnits(T)
    absV = abs.(V)
    off = within(absV) .+
          (a * (N + r) + b) * eps(real(T)) .* (abs.(K) * absV)
    return (; negative, _takenOff(V, multiply(K, V), off, inverse, N)..., V,
            inverse)
end

# The `term` −VᴴK*V that eliminating a chunk takes off the border's block,
# from V = [−W; I] and K*V as it is known, within `off` entrywise; and
# `bound`, z ↦ |Δ|z for z ≥ 0 and Δ what lies between it and
# P* + G*ᴴB*⁻¹G* (`_eliminated`): at most |V|ᴴoff, the rounding of the
# product with Vᴴ, and |ρ|ᴴ|B*⁻¹||ρ| for ρ the first N rows of K*V.
function _takenOff(V::Matrix{T}, KV::Matrix, off::Matrix{R}, inverse, N::Int
                   )::NamedTuple where {T, R}
    term = multiply(V', KV)
    a, b = _formationUnits(T)
    absKV = R.(abs.(KV))
    direct = transpose(R.(abs.(V))) *
             (off .+ R((a * size(V, 1) + b) * eps(real(T))) .* absKV)
    direct = (direct .+ transpose(direct)) ./ 2             # (as the term)
    ρ = absKV[1:N, :] .+ off[1:N, :]
    function bound(z::AbstractVector)::Vector
        x = R.(z)
        return N == 0 ? direct * x :
               direct * x .+ transpose(ρ) * inverse.bound(ρ * x)
    end
    return (; term = .-(term .+ term') ./ 2, bound)
end

# A chunk of the arrow eliminated again, its term in the extended type. Where
# the working precision certified B, its inverse and the bound of B*⁻¹ hold
# for the pieces' own matrix, and only K*V is taken again, from the pieces
# and without K* (`_formedTimes`); W is corrected by what the product shows
# it left, until the square that counts in is below the working precision's
# rounding of the border's block, whose scaling makes its entries of order
# one. A block the working precision did not certify is formed again whole.
_eliminatedAgain(count::_Count)::_Count = count
function _eliminatedAgain(block::NamedTuple)::NamedTuple
    (; K, N, formation, equilibration, inverse) = block
    block.term === nothing &&
        return merge(block, _eliminated(_formedIn(block, true)..., N))
    T = eltype(K)
    TE = _extendedType(T)
    # The bounds are formed in Float64, or in a working type beyond it:
    # their own rounding is what the certificates' halves cover.
    R = promote_type(Float64, real(T))
    V, KV = TE.(block.V), _formedTimes(formation, equilibration, block.V, TE)
    absV = R.(abs.(block.V))             # what K*V is summed of
    left(ρ::Matrix)::R = maximum(transpose(ρ) *
                                 inverse.bound(ρ * ones(R, size(ρ, 2))))
    for _ in 1:_CORRECTIONS
        N > 0 && left(R.(abs.(KV[1:N, :]))) > eps(real(T)) / 2^10 || break
        δ = zero(block.V)
        δ[1:N, :] .= .-inverse.times(T.(KV[1:N, :]))
        V .+= δ
        absV .+= abs.(δ)
        KV .+= _formedTimes(formation, equilibration, δ, TE)
    end
    # K*V as `_formedTimes` rounds it: the weighted Gram's sums run over the
    # columns too and beside the rows of S, whose entries of K are exact but
    # for their products; the fixed part twice for V's own rounding.
    a, b = _formationUnits(TE)
    terms = formation.terms + size(K, 1)
    within = _formationBound(formation, equilibration, collect(axes(K, 1)),
                             TE, terms)
    off = within(absV) .+ R((a * terms + 2b) * eps(real(TE))) .*
                          (R.(abs.(K)) * absV)
    return merge(block, _takenOff(V, KV, off, inverse, N))
end
# At most so many corrections of a chunk's W in the extended type. Each
# leaves of the error what the working precision's solve does of a
# right-hand side: at most a quarter of it, by the certificate, and as a rule
# far less.
const _CORRECTIONS = 8
