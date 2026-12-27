# The prototype of familyForms.jl at speed: what is of the columns alone is
# made once and held, and each point after it works in the working precision,
# with twice the precision only for the small matrices whose terms cancel.
# Nothing in the package loads this file; the README beside it says what it
# shows. It is included after familyForms.jl, whose helpers it uses.
#
# What the stress tests of the prototype say (README, "Where twice the
# precision is needed"): a solution answers to the last bit of a heavy
# column outside the span of the columns that hold it, and to nothing finer
# of the rest. So twice the precision is needed
#
# 1. for what a column leaves outside the columns before it, which is of
#    the columns alone: made once (`formsSetup`), on all supports at once, so
#    that every column of the quadratic is a combination U = R N of columns R
#    that are apart from each other, N to twice the precision;
# 2. for the core W = Σ N C Nᴴ on these columns and its factors, where
#    their terms cancel beside what holds x there: small matrices, formed and
#    factored in the working precision, with the sizes of their terms beside
#    them, and again in twice the precision where those say so (`_factors`).
#
# The independent factors are never formed over the rows: a factor is R l
# for a column l of L, W = LΔLᴴ, and the small system has LᴴGL for their
# products, G = RᴴD⁻¹R being that of the columns held. What a point costs
# over the rows is G, block by block, and a few products with R, all in the
# working precision and on columns that do not change: each block's part is
# independent of the others'.
module FastForms

using LinearAlgebra
using Random: Xoshiro
using Quadratics: Quadratics, Quadratic, isMixed
using ..FamilyForms: FamilyForms, NEAR, NOTHING

# How many times what is left of it, and what stands beside it, the terms of
# a pivot or of a force may be before they are formed in twice the precision.
const KAPPA = 16

# The groups that share columns of the basis: their numbers among the
# setup's, the columns of the basis that their cores stand on, where each
# group's columns are among those, and the clusters from this one on that it
# shares a block with.
struct Cluster
    groups::Vector{Int}
    columns::Vector{Int}
    places::Vector{Vector{Int}}
    meets::Vector{Int}
end

# The blocks that supports join, with what is held of their columns: the
# basis `R`, block by block (`R[i]` has the columns that meet the part's
# i-th block, whose rows are `rows[i]`, and `touching[i]` their numbers among
# the part's `m`), and its clusters. No column of one part depends on those
# of another, so that each part is solved by itself.
struct Part{T}
    rows::Vector{Vector{Int}}
    R::Vector{Matrix{T}}
    touching::Vector{Vector{Int}}
    m::Int
    clusters::Vector{Cluster}
end

"""
    FormsSetup

What `solveFast` holds from point to point, of the columns alone: the
`parts` that the supports of the factor groups divide the blocks into, each
with the basis of its groups' columns; each group's columns on its part's
basis, U = R N, in twice the precision (`N`), rounded (`Nw`) and in size
(`Na`); the rows that no group meets (`free`); and the groups' columns as
they were (`given`), by which a later point sees that it fits.
"""
struct FormsSetup{T, TE, RT}
    n::Int
    parts::Vector{Part{T}}
    free::Vector{Int}
    groups::Vector{Int}
    N::Vector{Matrix{TE}}
    Nw::Vector{Matrix{T}}
    Na::Vector{Matrix{RT}}
    given::Vector{Matrix{T}}
end

"""
    formsSetup(q; near = NEAR) -> FormsSetup

The basis of the columns of all factor groups of `q`, those of the largest
weight at `q` taken first: one that has more than `near` of its length
outside those before it, on whatever supports, joins them as it is, and of
any other only what it leaves, to twice the precision. It is of the columns
alone and holds for every quadratic with the same ones.
"""
function formsSetup(q::Quadratic{T}; near::Real = NEAR)::FormsSetup{T} where {T}
    isMixed(q) && throw(ArgumentError("not for real and complex blocks"))
    q = Quadratics._evenColumns(q)
    TE, RT = Quadratics._extendedType(T), real(T)
    layout = q.layout
    blocks = length(layout.sizes)
    rows = [Quadratics._globalRows(layout, [b]) for b in 1:blocks]
    groups = [g for (g, group) in enumerate(something(q.lowRank, ()))
              if size(group.U, 2) > 0]
    any(g -> q.lowRank[g].hard, groups) && throw(ArgumentError(
        "equalities are not in the fast form yet"))
    N = Vector{Matrix{TE}}(undef, length(groups))
    parts, free = Part{T}[], Int[]
    # A coupling joins its blocks as a support does.
    joined = [[q.lowRank[g].support for g in groups];
              [_blocksOf(rows, [coupling.globalRows; coupling.globalCols])
               for coupling in something(q.couplings, ())]]
    for component in _components(blocks, joined)
        members = [i for (i, g) in enumerate(groups)
                   if first(q.lowRank[g].support) in component]
        if isempty(members)
            append!(free, reduce(vcat, rows[component]))
            continue
        end
        start = cumsum([0; length.(rows[component])])
        place = Dict(b => start[i]+1:start[i+1]
                     for (i, b) in enumerate(component))
        within(support) = reduce(vcat, [collect(place[b]) for b in support])
        taken = [(i, j) for i in members
                 for j in axes(q.lowRank[groups[i]].U, 2)]
        weights = reduce(vcat, [FamilyForms._weights(q.lowRank[groups[i]].U,
                                                     q.lowRank[groups[i]].C)
                                for i in members])
        kept = (R = zeros(T, start[end], 0), Q = zeros(T, start[end], 0),
                S = zeros(T, 0, 0))
        coefficients = [TE[] for _ in taken]
        for k in sortperm(weights; rev = true)
            i, j = taken[k]
            group = q.lowRank[groups[i]]
            u = zeros(TE, start[end])
            u[within(group.support)] .= view(group.U, :, j)
            long = norm(u)
            iszero(long) && continue
            # (What it has outside the columns kept, in the working
            # precision first: a column far from their span needs no more.)
            given = T.(u)
            outside = norm(given .- kept.Q * (kept.Q' * given))
            a, left = outside > 2 * near * long ?
                      (zeros(TE, size(kept.R, 2)), u) :
                      FamilyForms._covered(kept, u)
            if outside > 2 * near * long || norm(left) > near * long
                kept, scale = FamilyForms._joined(kept, given)
                a = [zeros(TE, length(a)); scale]
            else
                zeroTo = NOTHING * eps(real(TE)) * long
                a, left = _few!(a, left, u, kept.R, zeroTo)
                while norm(left) > zeroTo && size(kept.R, 2) < start[end]
                    kept, scale = FamilyForms._joined(
                        kept, _onItsBlocks!(T.(left), values(place)))
                    rest = left .- scale .* kept.R[:, end]
                    more, left = FamilyForms._covered(kept, rest)
                    more, left = _few!(more, left, rest, kept.R, zeroTo)
                    a = [a; scale] .+ more
                end
            end
            coefficients[k] = a
        end
        meets = [[k for k in axes(kept.R, 2)
                  if any(!iszero, view(kept.R, place[b], k))]
                 for b in component]
        columns = Dict{Int, Vector{Int}}()
        for i in members
            mine = [k for (k, (g, _)) in enumerate(taken) if g == i]
            all_ = zeros(TE, size(kept.R, 2), length(mine))
            for (c, k) in enumerate(mine)
                all_[1:length(coefficients[k]), c] .= coefficients[k]
            end
            used = [k for k in axes(all_, 1) if any(!iszero, view(all_, k, :))]
            N[i], columns[i] = all_[used, :], used
        end
        push!(parts, Part{T}(
            rows[component],
            [kept.R[place[b], meets[i]] for (i, b) in enumerate(component)],
            meets, size(kept.R, 2),
            _clusters(members, columns, meets, size(kept.R, 2))))
    end
    return FormsSetup{T, TE, RT}(
        q.n, parts, free, groups, N, [T.(n) for n in N],
        [RT.(abs.(n)) for n in N], [copy(q.lowRank[g].U) for g in groups])
end

"""
    solveFast(setup, q) -> (; x, negativeCount, status, uncertainty, wide)
    solveFast(setup, q, B)

The stationary point of `q`, or the fields A⁻¹B, as `solveForms` gives them,
with what `formsSetup` made of the columns of `q` or of another quadratic
with the same ones. Each cluster's core is formed and factored in the
working precision, and in twice the precision where a pivot's or a force's
terms are more than `κ` times what they leave and what stands beside it
(`wide = :detect`; `:always` and `:never` are for comparison). `rounds` is
the most refinements in the working precision, and `estimate` whether the
uncertainty holds what random errors of the system's terms do to x, beside
what the cores' terms may have lost and the last refinement's step. `wide`
counts the clusters done in twice the precision. The parts are solved one
after another, each by a small system of its own; the status and the
uncertainty are the worst of theirs.
"""
function solveFast(setup::FormsSetup{T, TE, RT}, q::Quadratic{T},
                   B = nothing; κ::Real = KAPPA, wide::Symbol = :detect,
                   rounds::Int = 6, estimate::Bool = true
                   )::NamedTuple where {T, TE, RT}
    q = Quadratics._evenColumns(q)
    all(setup.given[i] == q.lowRank[g].U
        for (i, g) in enumerate(setup.groups)) ||
        throw(ArgumentError("the setup is of other columns"))
    d = FamilyForms._diagonal(q)
    P, coupled = q.couplings === nothing ? (Diagonal(d), falses(setup.n)) :
                 FamilyForms._pointwise(q)
    b = B === nothing ?
        reshape(q.b === nothing ? zeros(T, setup.n) : T.(q.b), :, 1) :
        Matrix{T}(B)
    x = similar(b)
    free = setup.free
    x[free, :] .= view(b, free, :) ./ view(d, free)
    negatives, widened = count(<(0), view(d, free)), 0
    status, uncertainty = any(iszero, view(d, free)) ? :singular : :converged,
                          zero(RT)
    for part in setup.parts
        now = _solvePart!(x, setup, part, q, d, P, coupled, b, B === nothing,
                          RT(κ), wide, rounds, estimate)
        widened += now.wide
        uncertainty = max(uncertainty, now.uncertainty)
        now.status === :singular && (status = :singular)
        status === :converged && (status = now.status)
        negatives += something(now.negatives, 0)
    end
    status === :converged && negatives > 0 && (status = :notConcave)
    return (; x = B === nothing ? vec(x) : x,
            negativeCount = status === :singular ? nothing : negatives,
            status, uncertainty, wide = widened)
end

# One part's rows of the solution, into x: its status (`:converged` where
# it is settled, whatever its count), its count of negative eigenvalues,
# its uncertainty and the clusters done in twice the precision.
function _solvePart!(x::Matrix{T}, setup::FormsSetup{T, TE, RT},
                     part::Part{T}, q::Quadratic{T}, d::AbstractVector, P,
                     coupled::AbstractVector{Bool}, b::Matrix{T},
                     offsets::Bool, κ::RT, wide::Symbol, rounds::Int,
                     estimate::Bool)::NamedTuple where {T, TE, RT}
    all_ = reduce(vcat, part.rows)                    # the part's rows of x
    lengths = cumsum([0; length.(part.rows)])
    local_ = [lengths[i]+1:lengths[i+1] for i in eachindex(part.rows)]
    n, m = length(all_), part.m
    d, b = d[all_], b[all_, :]
    P = P isa Diagonal ? Diagonal(d) : P[all_, all_]
    small = coupled[all_] .| (100 .* abs.(d) .<= maximum(abs, d)) .|
            (n <= 8 * m)
    S = findall(small)
    weight = ifelse.(small, zero(RT), inv.(d))        # D⁻¹ off the small rows
    G, gdiag = _gram(part, local_, d, small)
    times(γ) = _times(part, local_, n, γ)             # R γ
    adjoint(v) = _adjoint(part, local_, v)            # Rᴴ v
    h = adjoint(weight .* b)
    # Each cluster's independent factors, and the force that none takes.
    forms = map(part.clusters) do cluster
        I = cluster.columns
        scale = max(maximum(abs, view(h, I, :); init = zero(RT)),
                    _offsetScale(setup, q, cluster))
        _factors(setup, q, cluster, inv.(view(gdiag, I)), scale, κ, wide)
    end
    ρs = cumsum([0; [length(form.Δ) for form in forms]])
    ranges = [ρs[c]+1:ρs[c+1] for c in eachindex(forms)]
    s, ρ = length(S), ρs[end]
    g₀, Δ, β = zeros(T, m), zeros(RT, ρ), zeros(T, ρ)
    for (cluster, form, range) in zip(part.clusters, forms, ranges)
        g₀[cluster.columns] .= form.force
        Δ[range], β[range] = form.Δ, form.β
    end
    onto(γ) = _spread(part.clusters, forms, ranges, γ, m)      # L γ
    back(y) = _gathered(part.clusters, forms, ranges, y, ρ)    # Lᴴ y
    # The small system: the small rows of D, and the factors' forces.
    RS = _rowsOf(part, local_, S, n)
    K = zeros(T, s + ρ, s + ρ)
    K[1:s, 1:s] .= P[S, S]
    for (c, (cluster, form)) in enumerate(zip(part.clusters, forms))
        own = s .+ ranges[c]
        K[1:s, own] .= view(RS, :, cluster.columns) * form.L
        K[own, 1:s] .= view(K, 1:s, own)'
        for c′ in cluster.meets
            other = s .+ ranges[c′]
            block = form.L' * (view(G, cluster.columns,
                                    part.clusters[c′].columns) * forms[c′].L)
            K[own, other] .-= block
            c′ == c || (K[other, own] .-= block')
        end
    end
    for k in 1:ρ
        K[s+k, s+k] -= inv(Δ[k])
    end
    scaling = FamilyForms._equilibrating(K)
    M = Hermitian(scaling .* K .* scaling')
    factors = bunchkaufman(M, true; check = false)
    widened = count(form -> form.wide, forms)
    if !issuccess(factors) || FamilyForms._isSingular(M, factors)
        x[all_, :] .= T(NaN)
        return (; status = :singular, negatives = nothing,
                uncertainty = RT(Inf), wide = widened)
    end
    # [P R L; LᴴRᴴ −Δ⁻¹](x, f) = (bx, −bβ), the other rows of D eliminated.
    function solved(bx, bβ)
        both = scaling .* (factors \ (scaling .*
               [bx[S, :]; -bβ .- back(adjoint(weight .* bx))]))
        forces = both[s+1:end, :]
        rows = weight .* (bx .- times(onto(forces)))
        rows[S, :] .= view(both, 1:s, :)
        return rows, forces
    end
    # (The fields have no offsets, and so no force of theirs either.)
    bx = offsets ? b .- times(reshape(g₀, :, 1)) : b
    βs = offsets ? reshape(β, :, 1) : zeros(T, ρ, size(b, 2))
    y, f = solved(bx, βs)
    move = RT(Inf)
    for _ in 1:rounds
        Δy, Δf = solved(bx .- P * y .- times(onto(f)),
                        βs .+ back(adjoint(y)) .- f ./ Δ)
        y .+= Δy
        f .+= Δf
        move = FamilyForms._relative(Δy, y)
        move <= 4 * eps(RT) && break
    end
    lost = maximum(form -> form.lost, forms; init = zero(RT))
    uncertainty = max(lost, rounds > 0 ? move : zero(RT),
                      !estimate ? zero(RT) :
                      _uncertainty(part, local_, solved, onto, back, P, Δ, bx,
                                   βs, y, f))
    x[all_, :] .= y
    negatives = _negatives(factors.D) + count(<(0), view(d, .!small)) -
                count(>(0), Δ)
    return (; status = uncertainty > 1 / 1000 ? :unsettled : :converged,
            negatives, uncertainty, wide = widened)
end

# =============================================================================
# A cluster's core and its factors
# =============================================================================

# The independent factors of a cluster's families, on its columns of the
# basis: W = Σ N C Nᴴ = LΔLᴴ and the offsets β of the factors, with the
# `force` that none of them takes, the factors that hold nothing beside D
# among it. `beside` is what D holds along each column of the basis and
# `scale` the size of the arguments Rᴴx. In the working precision where the
# terms allow it, and otherwise in twice the precision, rounded once
# (`wide`); `lost` is what the rounding of the terms may then still have
# taken of a pivot or a force, relative to what holds x there.
function _factors(setup::FormsSetup{T, TE, RT}, q::Quadratic{T},
                  cluster::Cluster, beside::Vector{RT}, scale::RT, κ::Real,
                  wide::Symbol)::NamedTuple where {T, TE, RT}
    form = wide === :always ? nothing :
           _factored!(_core(T, setup.Nw, setup, q, cluster)..., beside, scale)
    boosted = form === nothing || (wide === :detect && form.ratio > κ)
    lost = boosted ? zero(RT) : eps(RT) * form.ratio
    if boosted
        form = _factored!(_core(TE, setup.N, setup, q, cluster)..., beside,
                          scale)
        lost = RT(eps(real(TE))) * form.ratio
    end
    L, Δ, η = T.(form.L), RT.(form.Δ), form.η
    # A factor that holds nothing beside D gives its force to the rest.
    reach = [abs(Δ[k]) * sum(abs.(view(L, :, k)) ./ sqrt.(beside))^2
             for k in eachindex(Δ)]
    holds = 100 .* reach .> eps(RT)
    force = T.(form.left .+ form.L[:, .!holds] * η[.!holds])
    return (; L = L[:, holds], Δ = Δ[holds],
            β = T.(η[holds] ./ form.Δ[holds]), force, wide = boosted, lost)
end

# The core W = Σ N C Nᴴ of a cluster's families and the force F = Σ N C β,
# in the type TW, with the sizes of their terms, Σ |N||C||N|ᴴ and
# Σ |N||C||β|.
function _core(::Type{TW}, N::Vector, setup::FormsSetup{T, TE, RT},
               q::Quadratic{T}, cluster::Cluster)::Tuple where {TW, T, TE, RT}
    mc = length(cluster.columns)
    W, F = zeros(TW, mc, mc), zeros(TW, mc)
    terms, termsF = zeros(RT, mc, mc), zeros(RT, mc)
    for (i, places) in zip(cluster.groups, cluster.places)
        group = q.lowRank[setup.groups[i]]
        C, β = Matrix(group.C), Vector(group.β)
        NC = N[i] * TW.(C)
        W[places, places] .+= NC * N[i]'
        F[places] .+= NC * TW.(β)
        sizes = setup.Na[i] * abs.(C)
        terms[places, places] .+= sizes * setup.Na[i]'
        termsF[places] .+= sizes * abs.(β)
    end
    return (W + W') / 2, F, terms, termsF
end

# W = LΔLᴴ and F = Lη + left for a Hermitian W, the largest pivot first, of
# one column or of two (Bunch and Parlett, as `FamilyForms._factored!`). The
# `terms` of an entry are what its rounding is ε of: the sizes of what was
# added up to it, and through the elimination what the rounding of the
# pivot's column, of the pivot and of the product bring to it, to first
# order. An entry that is zero to the rounding of its terms ends its column.
# `ratio` is the largest, over the pivots, kept or not, and the forces, of
# the terms over what they leave and what stands `beside`: of a pivot's
# over what is left of it and what D holds there, and of a force's over it
# and what the arguments, of size `scale`, bring against it. Times ε it is
# what the rounding may have taken of what holds x.
function _factored!(W::Matrix{TW}, F::Vector{TW}, terms::Matrix{RT},
                    termsF::Vector{RT}, beside::Vector{RT},
                    scale::RT)::NamedTuple where {TW, RT}
    m = length(F)
    L, Δ, η = zeros(TW, m, 0), real(TW)[], TW[]
    left, ratio = collect(1:m), zero(RT)
    over(terms_, holds) = iszero(terms_) ? zero(RT) : terms_ / holds
    while !isempty(left)
        K = FamilyForms._pivot(W, left)
        setdiff!(left, K)
        B = (W[K, K] + W[K, K]') / 2
        most, stands = maximum(view(terms, K, K)), minimum(view(beside, K))
        if any(abs.(B) .> NOTHING * eps(real(TW)) .* view(terms, K, K))
            λ, V = FamilyForms._diagonal(B)
            sizeV, sizeλ = RT.(abs.(V)), RT.(abs.(λ))
            column, y = W[:, K] * V, V' * F[K]
            l = column ./ transpose(λ)
            l[K, :] .= V
            # The sizes of l and y, and the terms of the column, of the
            # rotated pivot and of y.
            sizeL, sizeY = RT.(abs.(l)), RT.(abs.(y))
            termsColumn = (terms[:, K] * sizeV) ./ transpose(sizeλ)
            termsλ = [dot(view(sizeV, :, k), terms[K, K] * view(sizeV, :, k))
                      for k in eachindex(λ)] ./ sizeλ
            termsY = max.(sizeV' * termsF[K], sizeY)
            for k in eachindex(λ)
                holds = sizeλ[k] + stands
                ratio = max(ratio, over(most, holds),
                            over(termsY[k], sizeY[k] + holds * scale))
            end
            W .-= l .* transpose(λ) * l'
            F .-= l * y
            F[K] .= 0
            reach = sizeL .* transpose(sizeλ)                     # |W[:, K] V|
            terms .+= termsColumn * reach' .+ reach * termsColumn' .+
                      (sizeL .* transpose(termsλ .+ 1)) * reach'
            termsF .+= termsColumn * sizeY .+ sizeL * termsY .+
                       (sizeL .* transpose(termsλ)) * sizeY
            termsF[K] .= 0
            L = [L l]
            append!(Δ, λ)
            append!(η, y)
        else
            ratio = max(ratio, over(most, stands),
                        maximum(over(termsF[k],
                                     RT(abs(F[k])) + stands * scale)
                                for k in K))
        end
        W[K, :] .= 0
        W[:, K] .= 0
    end
    return (; L, Δ, η, left = F, ratio)
end

# The size of the arguments that the offsets of a cluster's families ask
# for: the largest offset over its column's length on the basis.
function _offsetScale(setup::FormsSetup{T, TE, RT}, q::Quadratic{T},
                      cluster::Cluster)::RT where {T, TE, RT}
    scale = zero(RT)
    for i in cluster.groups
        β = Vector(q.lowRank[setup.groups[i]].β)
        for j in eachindex(β)
            long = maximum(view(setup.Na[i], :, j); init = zero(RT))
            long > 0 && (scale = max(scale, RT(abs(β[j])) / long))
        end
    end
    return scale
end

# =============================================================================
# The products over the rows
# =============================================================================

# G = RᴴD⁻¹R over the rows of a part that are not `small`, block by block,
# and for each column of the basis Σ |r|²/|d| over all its rows: the inverse
# of what D holds along it. `local_` has each block's rows among the part's.
function _gram(part::Part{T}, local_::Vector, d::AbstractVector,
               small::AbstractVector{Bool})::Tuple where {T}
    RT = real(T)
    G, gdiag = zeros(T, part.m, part.m), zeros(RT, part.m)
    for (rows, R, touching) in zip(local_, part.R, part.touching)
        isempty(touching) && continue
        d_b, small_b = view(d, rows), view(small, rows)
        if !any(small_b) && all(>(0), d_b)
            scaled = R ./ sqrt.(d_b)
            block = scaled' * scaled
            view(G, touching, touching) .+= block
            view(gdiag, touching) .+= real.(diag(block))
        else
            scaled = R .* ifelse.(small_b, zero(RT), inv.(d_b))
            view(G, touching, touching) .+= R' * scaled
            view(gdiag, touching) .+= vec(sum(abs2.(R) ./ abs.(d_b); dims = 1))
        end
    end
    return G, gdiag
end

# R γ over a part's n rows, and Rᴴ v, block by block.
function _times(part::Part{T}, local_::Vector, n::Int,
                γ::AbstractMatrix)::Matrix{T} where {T}
    y = zeros(T, n, size(γ, 2))
    for (rows, R, touching) in zip(local_, part.R, part.touching)
        isempty(touching) || mul!(view(y, rows, :), R, γ[touching, :])
    end
    return y
end
function _adjoint(part::Part{T}, local_::Vector,
                  v::AbstractMatrix)::Matrix{T} where {T}
    y = zeros(T, part.m, size(v, 2))
    for (rows, R, touching) in zip(local_, part.R, part.touching)
        isempty(touching) || (y[touching, :] .+= R' * view(v, rows, :))
    end
    return y
end

# The rows S of a part's basis, as a matrix over all its columns.
function _rowsOf(part::Part{T}, local_::Vector, S::Vector{Int},
                 n::Int)::Matrix{T} where {T}
    RS = zeros(T, length(S), part.m)
    isempty(S) && return RS
    place = zeros(Int, n)
    place[S] .= eachindex(S)
    for (rows, R, touching) in zip(local_, part.R, part.touching)
        for (i, row) in enumerate(rows)
            place[row] == 0 && continue
            RS[place[row], touching] .= view(R, i, :)
        end
    end
    return RS
end

# L γ on the columns of the basis for the forces γ of all factors, and Lᴴ y
# for arguments y on the basis: cluster by cluster.
function _spread(clusters, forms, ranges, γ::AbstractMatrix, m::Int)::Matrix
    y = zeros(eltype(γ), m, size(γ, 2))
    for (cluster, form, range) in zip(clusters, forms, ranges)
        isempty(range) || (y[cluster.columns, :] .= form.L * view(γ, range, :))
    end
    return y
end
function _gathered(clusters, forms, ranges, y::AbstractMatrix, ρ::Int)::Matrix
    γ = zeros(eltype(y), ρ, size(y, 2))
    for (cluster, form, range) in zip(clusters, forms, ranges)
        isempty(range) || (γ[range, :] .= form.L' * view(y, cluster.columns, :))
    end
    return γ
end

# How far random errors as large as the rounding of the terms of the
# system's rows move x, relative to its size (`FamilyForms._uncertainty`,
# the factors' columns as R L).
function _uncertainty(part::Part{T}, local_::Vector, solved, onto, back, P,
                      Δ, bx, βs, x, f)::Real where {T}
    rng = Xoshiro(2)
    sizes = Part{T}(part.rows, [abs.(R) for R in part.R], part.touching,
                    part.m, Cluster[])
    # (|R L| is at most |R||L|, which `onto` and `back` take of sizes.)
    eb = abs.(bx) .+ abs.(P) * abs.(x) .+
         _times(sizes, local_, size(x, 1), abs.(onto(f)))
    eβ = abs.(βs) .+ abs.(back(_adjoint(sizes, local_, abs.(x)))) .+
         abs.(f ./ Δ)
    return maximum(1:3) do _
        Δx, _ = solved(eb .* randn(rng, T, size(eb)),
                       eβ .* randn(rng, T, size(eβ)))
        eps(real(T)) * FamilyForms._relative(Δx, x)
    end
end

# The negative eigenvalues of the block diagonal of a Bunch–Kaufman
# factorization, block by block.
function _negatives(D::AbstractMatrix)::Int
    N, negatives, k = size(D, 1), 0, 1
    while k <= N
        if k < N && !iszero(D[k+1, k])
            a, c, off = real(D[k, k]), real(D[k+1, k+1]), abs2(D[k+1, k])
            negatives += a * c < off ? 1 : a + c < 0 ? 2 : 0
            k += 2
        else
            negatives += real(D[k, k]) < 0
            k += 1
        end
    end
    return negatives
end

# =============================================================================
# The setup's structure
# =============================================================================

# The blocks that the supports join, as sorted lists.
function _components(blocks::Int, supports::Vector)::Vector{Vector{Int}}
    root = collect(1:blocks)
    find(b) = (while root[b] != b; b = root[b]; end; b)
    for support in supports, b in support
        a, c = find(first(support)), find(b)
        root[max(a, c)] = min(a, c)
    end
    roots = [find(b) for b in 1:blocks]
    return [findall(==(r), roots) for r in unique(roots)]
end

# The coefficients `a` of v = R a + left without those that are small
# beside what is left: the smallest first, while they add up to twice its
# length or to what is zero; and what is left then, to twice the precision.
# (What a column leaves is its rounding, in any direction, and has a small
# part along every column of the basis that shares its blocks; a column
# that takes no part in v at all gets a coefficient of pure rounding. By
# either the groups of those columns would share a core with v's. With the
# parts dropped, what is left still has near half its length outside the
# columns, where an eighth is asked for.)
function _few!(a::Vector{TE}, left::Vector{TE}, v::Vector{TE}, R::Matrix,
               zeroTo::Real)::Tuple where {TE}
    allowed, dropped = max(2 * norm(left), zeroTo), zero(real(TE))
    for k in sortperm(abs.(a))
        iszero(a[k]) && continue
        dropped + abs(a[k]) > allowed && break
        dropped += abs(a[k])
        a[k] = 0
    end
    return a, iszero(dropped) ? left : v .- R * a
end

# A column without its entries on the blocks, of rows `ranges`, where it is
# nothing beside itself: what the next column of the basis then takes.
function _onItsBlocks!(v::Vector{T}, ranges)::Vector{T} where {T}
    long = norm(v)
    for range in ranges
        norm(view(v, range)) <= eps(real(T)) * long && (view(v, range) .= 0)
    end
    return v
end

# The blocks that hold the rows `rows_`.
_blocksOf(rows::Vector{Vector{Int}}, rows_::AbstractVector)::Vector{Int} =
    [b for b in eachindex(rows) if any(in(Set(rows_)), rows[b])]

# The clusters of a part's groups (`members`, numbered among the setup's)
# that stand on common columns of its basis (`columns`, by group), with the
# later clusters that each one shares a block with.
function _clusters(members::Vector{Int}, columns::Dict{Int, Vector{Int}},
                   touching::Vector{Vector{Int}}, m::Int)::Vector{Cluster}
    root = Dict(i => i for i in members)
    find(i) = (while root[i] != i; i = root[i]; end; i)
    owner = zeros(Int, m)
    for i in members, k in columns[i]
        owner[k] == 0 && (owner[k] = i; continue)
        a, c = find(owner[k]), find(i)
        root[max(a, c)] = min(a, c)
    end
    roots = [find(i) for i in members]
    lists = [members[findall(==(r), roots)] for r in unique(roots)]
    all_ = [sort!(unique(reduce(vcat, [columns[i] for i in list])))
            for list in lists]
    cluster = zeros(Int, m)
    for (c, own) in enumerate(all_)
        cluster[own] .= c
    end
    meets = [Set{Int}([c]) for c in eachindex(lists)]
    for block in touching
        here = filter(>(0), unique(cluster[block]))
        for a in here, c in here
            a <= c && push!(meets[a], c)
        end
    end
    return [Cluster(list, own,
                    [[searchsortedfirst(own, k) for k in columns[i]]
                     for i in list], sort!(collect(meets[c])))
            for (c, (list, own)) in enumerate(zip(lists, all_))]
end

end
