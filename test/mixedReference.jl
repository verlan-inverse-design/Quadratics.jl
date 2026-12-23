# An independent dense reference for mixed real and complex quadratics,
# written from the mathematics alone (the developer notes' §3, "The
# mathematics of mixed fields", 1.1) and using nothing of the package,
# so that it shares none of the implementation's reasoning: test_mixed.jl
# checks the package's storage, kernels and realification against it. It
# gives the value of a quadratic, given by its parts in their natural
# fields, at a realified point (mixedValue), and its realified homogeneous
# matrix in BigFloat with the magnitudes of each entry's terms (denseMixed),
# by two routes checked against each other: polarization of the value, and
# the parts' realified entries assembled one by one (directMixed), whose
# matrix it returns.
# checkMixedReference() runs the self-check, as `julia mixedReference.jl`
# does.
#
# The variable. Blocks k = 1, …, K of nₖ coordinates, each real or
# complex: x ∈ V = ⊕ₖ 𝔽ₖ^{nₖ}, its coordinates numbered block by block. Its
# realification x_R ∈ ℝ^{n_R}, n_R = Σ_{real k} nₖ + 2 Σ_{complex k} nₖ,
# holds the blocks in order, oₖ rows before block k: a real block's
# coordinate i at row oₖ + i, a complex block's coordinate i at rows
# oₖ + 2i − 1 (Re) and oₖ + 2i (Im). On V, with x̂_R = (1, x_R),
#
#     q(x) = x̂_Rᵀ Q̂ x̂_R,    Q̂ real symmetric of order 1 + n_R,
#
# whose first row and column are the homogeneous ones: Q̂'s index of row ρ
# of x_R is 1 + ρ.
#
# The data: a NamedTuple whose parts may each be absent, nothing or empty.
#
#   sizes        Vector{Int}, the coordinates nₖ of each block
#   fields       Vector{Symbol}, :real or :complex for each block
#   c            real: the constant
#   b            per coordinate, real or complex: 2 Re(bᴴx), of which a
#                real block sees only Re bᵢ
#   bRows        real, per row: 2 bRowsᵀx_R
#   D            real, per coordinate: −Σᵢ Dᵢ|xᵢ|²
#   DRows        real, per row: −Σⱼ DRowsⱼ(x_R)ⱼ²
#   offsets      vector of (d, o), d real per coordinate and o per
#                coordinate, complex on complex blocks: −Σᵢ dᵢ|xᵢ − oᵢ|²
#                (a complex oᵢ on a real block moves only the constant,
#                by −dᵢ(Im oᵢ)²)
#   offsetsRows  vector of (d, o), real per row: −Σⱼ dⱼ((x_R)ⱼ − oⱼ)²
#   groups       vector of (U, β, C, support): support a sorted vector of
#                blocks; U real or complex, a row per coordinate of the
#                support's blocks stacked in block order, r columns; β of
#                length r (nothing: zero); C r × r Hermitian:
#                −ζᴴCζ, ζ = Uᴴx_S + β, x_S the support's coordinates
#   groupsRows   vector of (U, β, C, support), real: U a row per row of the
#                support's blocks stacked in block order, C symmetric:
#                −ζᵀCζ, ζ = Uᵀx_{R,S} + β, x_{R,S} the support's rows
#   couplings    vector of (k, l, rows, cols, ξ[, ports]): blocks k ≠ l,
#                rows local coordinates of block k and cols of block l, no
#                repeats within either, ξ real or complex, and the ports
#                (j, j′) of the rules on blocks k and l, (1, 1) where absent
#                (port 1 is the identity; a port beyond it needs a rule on
#                its block): −2 Re Σₘ conj((Lⱼx_k)[rowsₘ]) ξₘ (L_j′x_l)[colsₘ]
#   rules        vector of (block, Θ, L, K), at most one per block: a port
#                rule on a block of n coordinates, with the ports
#                L₁ = I, L₂, …, L_r (L = [L₂, …, L_r], each n × n), the
#                per-pixel blocks Θ (n × r × r, Hermitian at each pixel) and
#                the improper part K (n × r × r, symmetric at each pixel;
#                nothing for none, and on complex blocks only), real data on
#                a real block:
#                −Σᵢⱼₗ conj((Lⱼx)ᵢ) Θᵢⱼₗ (Lₗx)ᵢ − Re Σᵢⱼₗ (Lⱼx)ᵢ Kᵢⱼₗ (Lₗx)ᵢ

using LinearAlgebra, Random

# =============================================================================
# The data and the layout
# =============================================================================

# A part of the data, or nothing where it is absent, nothing or empty.
function mixedPart(data, name::Symbol)
    p = get(data, name, nothing)
    return p isa AbstractVector && isempty(p) ? nothing : p
end

# A number converted exactly to BigFloat, or to Complex{BigFloat}.
bigNumber(x::Real)::BigFloat = BigFloat(x)
bigNumber(z::Complex)::Complex{BigFloat} = Complex{BigFloat}(z)

# The rows block k occupies in x_R: nₖ on a real block, 2nₖ on a complex one.
function blockRowCount(data, k::Integer)::Int
    return data.fields[k] == :complex ? 2 * data.sizes[k] : data.sizes[k]
end

# The layout: each block's offsets in coordinates and in rows, the rows of
# each coordinate (one on a real block, the pair (Re, Im) on a complex
# one), the number of coordinates N and the number of rows n_R.
function mixedLayout(data)::NamedTuple
    K = length(data.sizes)
    coordinateOffsets, rowOffsets = zeros(Int, K), zeros(Int, K)
    rows = Vector{Int}[]
    N, nR = 0, 0
    for k in 1:K
        coordinateOffsets[k], rowOffsets[k] = N, nR
        for i in 1:data.sizes[k]
            push!(rows, data.fields[k] == :complex ?
                        [nR + 2i - 1, nR + 2i] : [nR + i])
        end
        N += data.sizes[k]
        nR += blockRowCount(data, k)
    end
    return (; coordinateOffsets, rowOffsets, rows, N, nR)
end

# The coordinates of a support's blocks, stacked in block order.
function supportCoordinates(data, L, support)::Vector{Int}
    return reduce(vcat, [collect(L.coordinateOffsets[k] .+ (1:data.sizes[k]))
                         for k in support])
end

# The rows of a support's blocks in x_R, stacked in block order.
function supportRows(data, L, support)::Vector{Int}
    return reduce(vcat, [collect(L.rowOffsets[k] .+
                                 (1:blockRowCount(data, k)))
                         for k in support])
end

# The ports of block k's rule in Complex{BigFloat}, L₁ = I first: [I] on a
# block without a rule.
function blockPorts(data, k::Integer)::Vector{Matrix{Complex{BigFloat}}}
    n = data.sizes[k]
    ports = [Matrix{Complex{BigFloat}}(I, n, n)]
    for rule in something(mixedPart(data, :rules), ())
        rule.block == k && append!(ports, [Complex{BigFloat}.(L)
                                           for L in rule.L])
    end
    return ports
end

# A coupling's ports, (1, 1) where it names none.
couplingPorts(coupling)::Tuple{Int, Int} = Tuple(get(coupling, :ports,
                                                     (1, 1)))

# A group's U, C and β in Complex{BigFloat}, β zero where absent.
function bigGroup(g)::Tuple
    U, C = Complex{BigFloat}.(g.U), Complex{BigFloat}.(g.C)
    β = get(g, :β, nothing)
    β = β === nothing ? zeros(Complex{BigFloat}, size(U, 2)) :
                        Complex{BigFloat}.(β)
    return U, C, β
end

# Throws an ArgumentError naming the part unless the data are as the format
# above says: lengths, real values where the format asks for them, sorted
# supports of distinct blocks, U's rows, C Hermitian (exactly), couplings
# between distinct blocks without repeated coordinates.
function checkMixedData(data)::Nothing
    need(ok, what) = ok || throw(ArgumentError("mixed data: " * what))
    sizes, fields = data.sizes, data.fields
    K = length(sizes)
    need(length(fields) == K, "one field per block")
    need(all(≥(1), sizes), "a block has no coordinates")
    need(all(in((:real, :complex)), fields), "fields are :real or :complex")
    L = mixedLayout(data)
    isReal(x) = eltype(x) <: Real
    c = mixedPart(data, :c)
    need(c === nothing || c isa Real, "c is real")
    b = mixedPart(data, :b)
    need(b === nothing || length(b) == L.N, "b: one value per coordinate")
    for name in (:bRows, :DRows)
        v = mixedPart(data, name)
        need(v === nothing || (isReal(v) && length(v) == L.nR),
             "$name: one real value per row")
    end
    D = mixedPart(data, :D)
    need(D === nothing || (isReal(D) && length(D) == L.N),
         "D: one real value per coordinate")
    for t in something(mixedPart(data, :offsets), ())
        need(isReal(t.d) && length(t.d) == L.N && length(t.o) == L.N,
             "offsets: real d and o per coordinate")
    end
    for t in something(mixedPart(data, :offsetsRows), ())
        need(isReal(t.d) && isReal(t.o) && length(t.d) == L.nR &&
             length(t.o) == L.nR, "offsetsRows: real d and o per row")
    end
    for (name, onRows) in ((:groups, false), (:groupsRows, true))
        for g in something(mixedPart(data, name), ())
            S = g.support
            need(!isempty(S) && issorted(S) && allunique(S) &&
                 all(in(1:K), S), "$name: a sorted support of distinct blocks")
            n = onRows ? sum(blockRowCount(data, k) for k in S) :
                         sum(sizes[k] for k in S)
            r = size(g.U, 2)
            β = get(g, :β, nothing)
            need(size(g.U, 1) == n && r ≥ 1, "$name: U's rows")
            need(β === nothing || length(β) == r, "$name: β's length")
            need(size(g.C) == (r, r) && ishermitian(g.C),
                 "$name: C Hermitian of U's rank")
            need(!onRows || (isReal(g.U) && isReal(g.C) &&
                             (β === nothing || isReal(β))),
                 "groupsRows: real data")
        end
    end
    ruleBlocks = Int[]
    for rule in something(mixedPart(data, :rules), ())
        b = rule.block
        need(b in 1:K && !(b in ruleBlocks), "rules: at most one per block")
        push!(ruleBlocks, b)
        n, r = sizes[b], 1 + length(rule.L)
        need(all(L -> size(L) == (n, n), rule.L), "rules: ports n × n")
        need(size(rule.Θ) == (n, r, r) &&
             all(i -> ishermitian(rule.Θ[i, :, :]), 1:n),
             "rules: Θ n × r × r, Hermitian at each pixel")
        κ = get(rule, :K, nothing)
        need(κ === nothing || (fields[b] == :complex && size(κ) == (n, r, r) &&
                               all(i -> issymmetric(κ[i, :, :]), 1:n)),
             "rules: K n × r × r, symmetric at each pixel, on a complex " *
             "block")
        need(fields[b] == :complex ||
             (isReal(rule.Θ) && all(isReal, rule.L)),
             "rules: real data on a real block")
    end
    for coupling in something(mixedPart(data, :couplings), ())
        k, l, rows, cols = coupling.k, coupling.l, coupling.rows, coupling.cols
        need(k in 1:K && l in 1:K && k != l, "couplings: two distinct blocks")
        need(length(rows) == length(cols) == length(coupling.ξ) ≥ 1,
             "couplings: rows, cols and ξ of one length")
        need(allunique(rows) && allunique(cols) &&
             all(in(1:sizes[k]), rows) && all(in(1:sizes[l]), cols),
             "couplings: distinct coordinates of their blocks")
        j, j′ = couplingPorts(coupling)
        need(1 ≤ j ≤ length(blockPorts(data, k)) &&
             1 ≤ j′ ≤ length(blockPorts(data, l)),
             "couplings: ports of the rules on their blocks")
    end
    return nothing
end

# =============================================================================
# The value
# =============================================================================

# q at the realified point y, on the layout L, from the formula term by
# term in Complex{BigFloat}: the point x ∈ V is read from y (real blocks
# real), the parts in coordinates are evaluated on x and those on rows on
# y. Data are not checked.
function mixedValueAt(data, L, y::AbstractVector{<:Real})::BigFloat
    yb = BigFloat.(y)
    x = [length(ρ) == 1 ? complex(yb[ρ[1]]) : complex(yb[ρ[1]], yb[ρ[2]])
         for ρ in L.rows]
    v = zero(Complex{BigFloat})
    c = mixedPart(data, :c)
    c === nothing || (v += bigNumber(c))
    b = mixedPart(data, :b)
    for i in 1:(b === nothing ? 0 : L.N)            # 2 Re(bᴴx)
        v += 2 * real(conj(bigNumber(b[i])) * x[i])
    end
    bRows = mixedPart(data, :bRows)
    for j in 1:(bRows === nothing ? 0 : L.nR)       # 2 bRowsᵀx_R
        v += 2 * bigNumber(bRows[j]) * yb[j]
    end
    D = mixedPart(data, :D)
    for i in 1:(D === nothing ? 0 : L.N)            # −Σ Dᵢ|xᵢ|²
        v -= bigNumber(D[i]) * abs2(x[i])
    end
    DRows = mixedPart(data, :DRows)
    for j in 1:(DRows === nothing ? 0 : L.nR)       # −Σ DRowsⱼ yⱼ²
        v -= bigNumber(DRows[j]) * yb[j]^2
    end
    for t in something(mixedPart(data, :offsets), ()), i in 1:L.N
        v -= bigNumber(t.d[i]) * abs2(x[i] - bigNumber(t.o[i]))
    end
    for t in something(mixedPart(data, :offsetsRows), ()), j in 1:L.nR
        v -= bigNumber(t.d[j]) * (yb[j] - bigNumber(t.o[j]))^2
    end
    for g in something(mixedPart(data, :groups), ())  # −ζᴴCζ, ζ = Uᴴx_S + β
        S = supportCoordinates(data, L, g.support)
        U, C, β = bigGroup(g)
        r = length(β)
        ζ = [β[a] + sum(conj(U[s, a]) * x[S[s]] for s in eachindex(S))
             for a in 1:r]
        v -= sum(conj(ζ[a]) * C[a, a′] * ζ[a′] for a in 1:r, a′ in 1:r)
    end
    for g in something(mixedPart(data, :groupsRows), ())
        S = supportRows(data, L, g.support)    # −ζᵀCζ, ζ = Uᵀx_{R,S} + β
        U, C, β = bigGroup(g)
        r = length(β)
        ζ = [β[a] + sum(U[s, a] * yb[S[s]] for s in eachindex(S))
             for a in 1:r]
        v -= sum(ζ[a] * C[a, a′] * ζ[a′] for a in 1:r, a′ in 1:r)
    end
    # Block k's coordinates, and the values of its rule's port j there.
    block(k) = x[L.coordinateOffsets[k] .+ (1:data.sizes[k])]
    port(k, j) = blockPorts(data, k)[j] * block(k)
    for coupling in something(mixedPart(data, :couplings), ())
        j, j′ = couplingPorts(coupling)
        u, w = port(coupling.k, j), port(coupling.l, j′)
        for m in eachindex(coupling.ξ)     # −2 Re(conj((Lⱼx)ᵣ) ξ (L_j′x)_c)
            ξ = bigNumber(coupling.ξ[m])
            v -= 2 * real(conj(u[coupling.rows[m]]) * ξ * w[coupling.cols[m]])
        end
    end
    for rule in something(mixedPart(data, :rules), ())
        Z = [port(rule.block, j) for j in 1:(1 + length(rule.L))]
        K = get(rule, :K, nothing)
        for i in axes(rule.Θ, 1), j in eachindex(Z), l in eachindex(Z)
            v -= conj(Z[j][i]) * bigNumber(rule.Θ[i, j, l]) * Z[l][i]
            K === nothing ||
                (v -= real(Z[j][i] * bigNumber(K[i, j, l]) * Z[l][i]))
        end
    end
    return real(v)
end

# q at the realified point xR, of any real element type, from the formula
# term by term in Complex{BigFloat} (mixedValueAt), the data checked.
function mixedValue(data, xR::AbstractVector{<:Real})::BigFloat
    checkMixedData(data)
    L = mixedLayout(data)
    length(xR) == L.nR ||
        throw(DimensionMismatch("xR has $(length(xR)) rows, not $(L.nR)"))
    return mixedValueAt(data, L, xR)
end

# =============================================================================
# The realified matrix: polarization, and the direct route
# =============================================================================

# The homogeneous matrix Q̂ (order 1 + n) of a quadratic function f on ℝⁿ,
# f(x) = x̂ᵀQ̂x̂ with x̂ = (1, x), from values of f alone. With eᵢ the unit
# vectors and f₀ = f(0), f(±eᵢ) = f₀ ± 2Q̂[1, 1+i] + Q̂[1+i, 1+i] and
# f(eᵢ + eⱼ) = f(eᵢ) + f(eⱼ) − f₀ + 2Q̂[1+i, 1+j], so
#     Q̂[1, 1]     = f₀,
#     Q̂[1, 1+i]   = (f(eᵢ) − f(−eᵢ))/4,
#     Q̂[1+i, 1+i] = (f(eᵢ) + f(−eᵢ))/2 − f₀,
#     Q̂[1+i, 1+j] = (f(eᵢ + eⱼ) − f(eᵢ) − f(eⱼ) + f₀)/2,
# each set with its mirror.
function polarize(f, n::Integer)::Matrix{BigFloat}
    function point(entries::Pair...)
        x = zeros(BigFloat, n)
        for (i, value) in entries
            x[i] = value
        end
        return x
    end
    Q = zeros(BigFloat, n + 1, n + 1)
    f₀ = f(point())
    fPlus = [f(point(i => 1)) for i in 1:n]
    fMinus = [f(point(i => -1)) for i in 1:n]
    Q[1, 1] = f₀
    for i in 1:n
        Q[1, 1 + i] = Q[1 + i, 1] = (fPlus[i] - fMinus[i]) / 4
        Q[1 + i, 1 + i] = (fPlus[i] + fMinus[i]) / 2 - f₀
    end
    for i in 1:n, j in (i + 1):n
        Q[1 + i, 1 + j] = Q[1 + j, 1 + i] =
            (f(point(i => 1, j => 1)) - fPlus[i] - fPlus[j] + f₀) / 2
    end
    return Q
end

# The realified entries, derived. A term of q is sesquilinear in the
# coordinates. With xₚ = u + iv and x_p′ = s + it (v = 0 or t = 0 on a real
# block, and the homogeneous coordinate a real 1),
#
#     Re(x̄ₚ h x_p′) = Re h (us + vt) + Im h (vs − ut),
#
# so a coefficient h from coordinate p to p′ has, on (p's rows) × (p′'s
# rows), the realified block [Re h  −Im h; Im h  Re h] = Re h·I₂ + Im h·J₂,
# cut to its first row where p is real and to its first column where p′
# is: [Re h] between real coordinates, [Re h  −Im h] from a real p to a
# complex p′, [Re h; Im h] from a complex p to a real p′. On Q̂'s indices
# (1 + row), named by the variables they carry (u, v for p; s, t for p′):
#
#   c                  Q̂[1, 1] += c
#   2 Re(b̄ₚxₚ)         Q̂[1, u] += Re bₚ, Q̂[1, v] += Im bₚ
#   −Dₚ|xₚ|²           Q̂[u, u] −= Dₚ, Q̂[v, v] −= Dₚ
#   −d|xₚ − o|²        as D, with Q̂[1, u] += d Re o, Q̂[1, v] += d Im o,
#                      Q̂[1, 1] −= d|o|²
#   coupling ξ         h = −ξ: Q̂[u, s] −= Re ξ, Q̂[u, t] += Im ξ,
#                      Q̂[v, s] −= Im ξ, Q̂[v, t] −= Re ξ
#   on ports (j, j′)   for each p of block k and p′ of block l, ξ replaced
#                      by conj(Lⱼ[r, p]) ξ L_j′[c, p′]
#   rule (Θ, L)        h = −Σᵢⱼₗ conj(Lⱼ[i, p]) Θᵢⱼₗ Lₗ[i, p′] from every
#                      p to every p′ of its block (both orders, so no
#                      mirror): Q̂[u, s] += Re h, Q̂[u, t] −= Im h,
#                      Q̂[v, s] += Im h, Q̂[v, t] += Re h
#   improper part K    a bilinear coefficient g = −Σᵢⱼₗ Lⱼ[i, p] Kᵢⱼₗ
#                      Lₗ[i, p′], Re(xₚ g x_p′) = Re g (us − vt) −
#                      Im g (ut + vs): Q̂[u, s] += Re g, Q̂[u, t] −= Im g,
#                      Q̂[v, s] −= Im g, Q̂[v, t] −= Re g
#   group (U, β, C)    ζ = Σ_α w_α (x̂_R)_α with w₁ = β, w_u = conj(U[σ, :])
#                      and w_v = i conj(U[σ, :]) for the support's σ-th
#                      coordinate p; −ζᴴCζ = −Σ_{α,γ} x̂_α x̂_γ w_αᴴCw_γ, so
#                      Q̂[α, γ] −= Re(w_αᴴ C w_γ), that is h = −(UCUᴴ)_{pp′}
#   parts on rows      real entries on their rows, as on a real block:
#                      Q̂[1, 1+j] += bRowsⱼ, Q̂[1+j, 1+j] −= DRowsⱼ, the
#                      offsets likewise, and a real group with
#                      w_{1+ρ} = U[σ, :] for its support's σ-th row ρ
#
# each entry off the diagonal with its mirror. The magnitude of an entry is
# the sum of the moduli of the complex terms that enter it (|ξ|, |bₚ|,
# |w_αa||C_aa′||w_γa′|, …), which bound the real terms and set the scale of
# the rounding of any evaluation that forms the entry from these data.

# Q̂ by the direct route, each part's realified entries assembled term by
# term as derived above, and the magnitudes M of each entry's terms.
# Returns (Q̂₂, M), in BigFloat.
function directMixed(data)::Tuple{Matrix{BigFloat}, Matrix{BigFloat}}
    checkMixedData(data)
    L = mixedLayout(data)
    n = 1 + L.nR
    Q₂, M = zeros(BigFloat, n, n), zeros(BigFloat, n, n)
    function entry!(α, γ, value, magnitude)
        Q₂[α, γ] += value
        M[α, γ] += magnitude
        return nothing
    end
    # An entry and its mirror, once on the diagonal.
    function pair!(α, γ, value, magnitude)
        entry!(α, γ, value, magnitude)
        α == γ || entry!(γ, α, value, magnitude)
        return nothing
    end
    # Q̂'s indices of coordinate p: its Re row's, and its Im row's or nothing.
    reIndex(p) = 1 + L.rows[p][1]
    imIndex(p) = length(L.rows[p]) == 2 ? 1 + L.rows[p][2] : nothing
    # −ζᴴCζ with ζ = Σ_α w_α x̂_α, W the pairs (α, w_α).
    function group!(W, C)
        for (α, wα) in W, (γ, wγ) in W, a in axes(C, 1), a′ in axes(C, 2)
            t = conj(wα[a]) * C[a, a′] * wγ[a′]
            entry!(α, γ, -real(t), abs(t))
        end
        return nothing
    end
    c = mixedPart(data, :c)
    c === nothing || entry!(1, 1, bigNumber(c), abs(bigNumber(c)))
    b = mixedPart(data, :b)
    for p in 1:(b === nothing ? 0 : L.N)
        bₚ = bigNumber(b[p])
        pair!(1, reIndex(p), real(bₚ), abs(bₚ))
        imIndex(p) === nothing || pair!(1, imIndex(p), imag(bₚ), abs(bₚ))
    end
    bRows = mixedPart(data, :bRows)
    for j in 1:(bRows === nothing ? 0 : L.nR)
        pair!(1, 1 + j, bigNumber(bRows[j]), abs(bigNumber(bRows[j])))
    end
    D = mixedPart(data, :D)
    for p in 1:(D === nothing ? 0 : L.N), ρ in L.rows[p]
        entry!(1 + ρ, 1 + ρ, -bigNumber(D[p]), abs(bigNumber(D[p])))
    end
    DRows = mixedPart(data, :DRows)
    for j in 1:(DRows === nothing ? 0 : L.nR)
        entry!(1 + j, 1 + j, -bigNumber(DRows[j]), abs(bigNumber(DRows[j])))
    end
    for t in something(mixedPart(data, :offsets), ()), p in 1:L.N
        d, o = bigNumber(t.d[p]), bigNumber(t.o[p])
        for ρ in L.rows[p]
            entry!(1 + ρ, 1 + ρ, -d, abs(d))
        end
        pair!(1, reIndex(p), d * real(o), abs(d * o))
        imIndex(p) === nothing || pair!(1, imIndex(p), d * imag(o), abs(d * o))
        entry!(1, 1, -d * abs2(o), abs(d) * abs2(o))
    end
    for t in something(mixedPart(data, :offsetsRows), ()), j in 1:L.nR
        d, o = bigNumber(t.d[j]), bigNumber(t.o[j])
        entry!(1 + j, 1 + j, -d, abs(d))
        pair!(1, 1 + j, d * o, abs(d * o))
        entry!(1, 1, -d * o^2, abs(d) * o^2)
    end
    # −2 Re(x̄ₚ h x_p′) between coordinates of distinct blocks, with the
    # magnitude of its terms.
    function coupling!(p, p′, h, magnitude)
        u, v = reIndex(p), imIndex(p)
        s, t = reIndex(p′), imIndex(p′)
        pair!(u, s, -real(h), magnitude)
        v === nothing || pair!(v, s, -imag(h), magnitude)
        t === nothing || pair!(u, t, imag(h), magnitude)
        v === nothing || t === nothing || pair!(v, t, -real(h), magnitude)
        return nothing
    end
    # The coordinates of block k.
    coordinates(k) = L.coordinateOffsets[k] .+ (1:data.sizes[k])
    for coupling in something(mixedPart(data, :couplings), ()),
        m in eachindex(coupling.ξ)
        ξ = bigNumber(coupling.ξ[m])
        j, j′ = couplingPorts(coupling)
        if (j, j′) == (1, 1)
            coupling!(L.coordinateOffsets[coupling.k] + coupling.rows[m],
                      L.coordinateOffsets[coupling.l] + coupling.cols[m],
                      ξ, abs(ξ))
            continue
        end
        Lⱼ = blockPorts(data, coupling.k)[j][coupling.rows[m], :]
        Lⱼ′ = blockPorts(data, coupling.l)[j′][coupling.cols[m], :]
        for (a, p) in enumerate(coordinates(coupling.k)),
            (a′, p′) in enumerate(coordinates(coupling.l))
            h = conj(Lⱼ[a]) * ξ * Lⱼ′[a′]
            iszero(h) || coupling!(p, p′, h, abs(Lⱼ[a]) * abs(ξ) * abs(Lⱼ′[a′]))
        end
    end
    for rule in something(mixedPart(data, :rules), ())
        ports = blockPorts(data, rule.block)
        Θ = bigNumber.(rule.Θ)
        K = get(rule, :K, nothing)
        K === nothing || (K = bigNumber.(K))
        r = length(ports)
        for (a, p) in enumerate(coordinates(rule.block)),
            (a′, p′) in enumerate(coordinates(rule.block))
            h, hMagnitude = zero(Complex{BigFloat}), zero(BigFloat)
            g, gMagnitude = zero(Complex{BigFloat}), zero(BigFloat)
            for i in axes(Θ, 1), j in 1:r, l in 1:r
                term = conj(ports[j][i, a]) * Θ[i, j, l] * ports[l][i, a′]
                h, hMagnitude = h - term, hMagnitude + abs(term)
                K === nothing && continue
                term = ports[j][i, a] * K[i, j, l] * ports[l][i, a′]
                g, gMagnitude = g - term, gMagnitude + abs(term)
            end
            u, v = reIndex(p), imIndex(p)
            s, t = reIndex(p′), imIndex(p′)
            entry!(u, s, real(h), hMagnitude)
            t === nothing || entry!(u, t, -imag(h), hMagnitude)
            v === nothing || entry!(v, s, imag(h), hMagnitude)
            v === nothing || t === nothing || entry!(v, t, real(h), hMagnitude)
            K === nothing && continue
            entry!(u, s, real(g), gMagnitude)
            entry!(u, t, -imag(g), gMagnitude)
            entry!(v, s, -imag(g), gMagnitude)
            entry!(v, t, -real(g), gMagnitude)
        end
    end
    for g in something(mixedPart(data, :groups), ())
        U, C, β = bigGroup(g)
        W = Tuple{Int, Vector{Complex{BigFloat}}}[(1, β)]
        for (σ, p) in enumerate(supportCoordinates(data, L, g.support))
            w = conj.(U[σ, :])
            push!(W, (reIndex(p), w))
            imIndex(p) === nothing || push!(W, (imIndex(p), im .* w))
        end
        group!(W, C)
    end
    for g in something(mixedPart(data, :groupsRows), ())
        U, C, β = bigGroup(g)
        W = Tuple{Int, Vector{Complex{BigFloat}}}[(1, β)]
        for (σ, ρ) in enumerate(supportRows(data, L, g.support))
            push!(W, (1 + ρ, U[σ, :]))
        end
        group!(W, C)
    end
    return Q₂, M
end

# The realified homogeneous matrix Q̂ of the data in BigFloat, order
# 1 + n_R with the homogeneous row and column first, by the direct route
# (directMixed), with the magnitudes M of each entry's terms, checked
# against the polarization of the value (polarize of mixedValueAt): the two
# must agree to rtol times the largest magnitude, or the call fails. The
# direct route's entries are returned (made exactly symmetric), each
# rounded on the scale of its own terms, where the polarization of a value
# rounds on the scale of the largest (an entry of 10⁻¹⁰⁰ beside a linear
# part of one, as the stress campaigns scale them, is lost in it). Returns
# (Q̂, M).
function denseMixed(data; rtol::Real = sqrt(eps(BigFloat)))::Tuple
    checkMixedData(data)
    L = mixedLayout(data)
    Q = polarize(y -> mixedValueAt(data, L, y), L.nR)
    Q₂, M = directMixed(data)
    gap = maximum(abs, Q - Q₂; init = zero(BigFloat))
    gap ≤ rtol * maximum(M; init = zero(BigFloat)) ||
        error("denseMixed: polarization and the direct route differ by " *
              "$(Float64(gap))")
    return (Q₂ + transpose(Q₂)) / 2, M
end

# =============================================================================
# The complex oracle
# =============================================================================

# The complex Hermitian matrix A of q's quadratic part, q = … − xᴴAx on ℂᴺ,
# from parts given in coordinates, by loops: D and the offsets' weights on
# the diagonal, (UCUᴴ)_{pp′} of each group on its support, and each
# coupling's ξ at (p, p′) with ξ̄ at (p′, p). On all-complex data V = ℂᴺ, and
# the realified quadratic part A_R = −Q̂[2:end, 2:end] is A realified.
function complexQuadraticPart(data)::Matrix{Complex{BigFloat}}
    checkMixedData(data)
    for name in (:bRows, :DRows, :offsetsRows, :groupsRows)
        mixedPart(data, name) === nothing ||
            throw(ArgumentError("complexQuadraticPart: $name is on rows"))
    end
    L = mixedLayout(data)
    A = zeros(Complex{BigFloat}, L.N, L.N)
    D = mixedPart(data, :D)
    for p in 1:(D === nothing ? 0 : L.N)
        A[p, p] += bigNumber(D[p])
    end
    for t in something(mixedPart(data, :offsets), ()), p in 1:L.N
        A[p, p] += bigNumber(t.d[p])
    end
    for g in something(mixedPart(data, :groups), ())
        S = supportCoordinates(data, L, g.support)
        U, C, _ = bigGroup(g)
        for (σ, p) in enumerate(S), (σ′, p′) in enumerate(S),
            a in axes(C, 1), a′ in axes(C, 2)
            A[p, p′] += U[σ, a] * C[a, a′] * conj(U[σ′, a′])
        end
    end
    coordinates(k) = L.coordinateOffsets[k] .+ (1:data.sizes[k])
    for coupling in something(mixedPart(data, :couplings), ()),
        m in eachindex(coupling.ξ)
        j, j′ = couplingPorts(coupling)
        Lⱼ = blockPorts(data, coupling.k)[j][coupling.rows[m], :]
        Lⱼ′ = blockPorts(data, coupling.l)[j′][coupling.cols[m], :]
        ξ = bigNumber(coupling.ξ[m])
        for (a, p) in enumerate(coordinates(coupling.k)),
            (a′, p′) in enumerate(coordinates(coupling.l))
            h = conj(Lⱼ[a]) * ξ * Lⱼ′[a′]
            A[p, p′] += h
            A[p′, p] += conj(h)
        end
    end
    for rule in something(mixedPart(data, :rules), ())
        get(rule, :K, nothing) === nothing || throw(ArgumentError(
            "complexQuadraticPart: an improper part is not complex-linear"))
        ports = blockPorts(data, rule.block)
        S = coordinates(rule.block)
        for (a, p) in enumerate(S), (a′, p′) in enumerate(S),
            i in axes(rule.Θ, 1), j in eachindex(ports), l in eachindex(ports)
            A[p, p′] += conj(ports[j][i, a]) * bigNumber(rule.Θ[i, j, l]) *
                        ports[l][i, a′]
        end
    end
    return A
end

# The eigenvalues, in increasing order, of a Hermitian (or real symmetric)
# matrix by cyclic Jacobi in its own arithmetic: a pivot a_pq = g·e, with
# g = |a_pq| and |e| = 1, is zeroed by G = diag(1, ē)·[c s; −s c] on the
# plane (p, q), t = s/c the smaller root of t² + 2τt − 1 = 0 and
# τ = (a_qq − a_pp)/(2g). Sweeps stop once the off-diagonal part is below
# BigFloat's ε times the matrix's norm.
function jacobiEigenvalues(A₀::AbstractMatrix)::Vector{BigFloat}
    A = copy(A₀)
    n = size(A, 1)
    tolerance = eps(BigFloat) * norm(A)
    converged = false
    for sweep in 1:100
        off = sqrt(sum(abs2(A[i, j]) for i in 1:n, j in 1:n if i != j;
                       init = zero(BigFloat)))
        converged = off ≤ tolerance
        converged && break
        for p in 1:(n - 1), q in (p + 1):n
            g = abs(A[p, q])
            iszero(g) && continue
            e = A[p, q] / g
            τ = (real(A[q, q]) - real(A[p, p])) / (2g)
            t = (τ ≥ 0 ? 1 : -1) / (abs(τ) + sqrt(1 + τ^2))
            c = 1 / sqrt(1 + t^2)
            s = t * c
            for i in 1:n                          # A ← AG
                left, right = A[i, p], A[i, q]
                A[i, p] = c * left - s * conj(e) * right
                A[i, q] = s * left + c * conj(e) * right
            end
            for j in 1:n                          # A ← GᴴA
                top, bottom = A[p, j], A[q, j]
                A[p, j] = c * top - s * e * bottom
                A[q, j] = s * top + c * e * bottom
            end
            A[p, q] = A[q, p] = 0
        end
    end
    converged || error("jacobiEigenvalues: no convergence in 100 sweeps")
    return sort(real.(diag(A)))
end

# =============================================================================
# Random data
# =============================================================================

# Random data on the given layout (by default 4 or 5 blocks of 1 to 3
# coordinates, at least two of each field), with every kind of part: c; b
# and D; two offset parts; groups on one complex block (complex data, and
# real data), on one real block, on several blocks, and on a real and a
# complex block (complex data, and real data), of rank 1 to 3; couplings
# real–real, real–complex, complex–real and complex–complex, each with
# real ξ and, where a complex block takes part, with complex ξ; and with
# rows = true the parts on rows: bRows, DRows (unequal on a complex
# pair), an offset part, and real groups on one complex block's rows and on
# several blocks'. Real blocks get real data unless invisible = true, which
# adds the parts §1.1 of the plan calls invisible: imaginary parts of b and
# of the offsets' centres on real blocks, complex ξ between real blocks, and
# complex groups on real blocks alone. With rules = true, drawn after the
# rest (so the other parts are those of the same rng without them): a port
# rule of 2 or 3 ports on a complex block (its ports real a quarter of the
# time), with an improper part unless improper = false, and one on a real
# block, each coupled on a port beyond 1 to every block without a rule.
# Values are of type T (or Complex{T}); a T wider than Float64 gets bits
# beyond Float64's, so that products of three values round at 256 bits.
function randomMixedData(rng::AbstractRNG; sizes = nothing,
                         fields = nothing, rows::Bool = true,
                         invisible::Bool = false, rules::Bool = false,
                         improper::Bool = true,
                         T::Type{<:AbstractFloat} = Float64)::NamedTuple
    if fields === nothing
        K = sizes === nothing ? rand(rng, 4:5) : length(sizes)
        balanced = [:real, :complex, :real, :complex]
        fields = shuffle(rng, vcat(balanced[1:min(K, 4)],
                                   rand(rng, [:real, :complex],
                                        max(K - 4, 0))))
    end
    K = length(fields)
    sizes = sizes === nothing ? rand(rng, 1:3, K) : sizes
    L = mixedLayout((; sizes, fields))
    realBlocks = findall(==(:real), fields)
    complexBlocks = findall(==(:complex), fields)
    onComplex = [fields[k] == :complex for k in 1:K for _ in 1:sizes[k]]
    # Normal values of type T, or Complex{T} with complex = true: Float64
    # draws, with further bits for a wider T.
    function draw(dims::Integer...; complex::Bool = false)
        normal() = T == Float64 ? randn(rng, dims...) :
                   T.(randn(rng, dims...)) .+
                   T.(randn(rng, dims...)) .* T(2)^-60
        return complex ? normal() .+ im .* normal() : normal()
    end
    # A value per coordinate: complex on complex blocks, and on real blocks
    # with invisible = true.
    natural() = [z || invisible ? draw(; complex = true) : complex(draw())
                 for z in onComplex]
    # A group on a support, in coordinates or on rows, complex or real.
    function group(support, complexData; onRows = false)
        n = onRows ? sum(blockRowCount((; sizes, fields), k) for k in support) :
                     sum(sizes[support])
        r = rand(rng, 1:3)
        G = draw(r, r; complex = complexData)
        return (U = draw(n, r; complex = complexData),
                β = draw(r; complex = complexData),
                C = (G + G') / 2, support = sort(support))
    end
    several() = sort(randperm(rng, K)[1:rand(rng, 2:K)])
    groups = []
    if !isempty(complexBlocks)
        push!(groups, group([rand(rng, complexBlocks)], true))
        push!(groups, group([rand(rng, complexBlocks)], false))
    end
    isempty(realBlocks) ||
        push!(groups, group([rand(rng, realBlocks)], invisible))
    if K ≥ 2
        S = several()
        push!(groups, group(S, invisible || :complex in fields[S]))
    end
    if !isempty(realBlocks) && !isempty(complexBlocks)
        S = sort([rand(rng, realBlocks), rand(rng, complexBlocks)])
        push!(groups, group(S, true))
        push!(groups, group(S, false))
    end
    groupsRows = []
    if rows
        isempty(complexBlocks) || push!(groupsRows,
            group([rand(rng, complexBlocks)], false; onRows = true))
        K ≥ 2 && push!(groupsRows, group(several(), false; onRows = true))
    end
    couplings = []
    for (fk, fl) in ((:real, :real), (:real, :complex),
                     (:complex, :real), (:complex, :complex))
        pairs = [(k, l) for k in 1:K for l in 1:K
                 if k != l && fields[k] == fk && fields[l] == fl]
        isempty(pairs) && continue
        for complexξ in (false, true)
            complexξ && fk == fl == :real && !invisible && continue
            k, l = rand(rng, pairs)
            m = rand(rng, 1:min(sizes[k], sizes[l]))
            push!(couplings, (k = k, l = l,
                              rows = randperm(rng, sizes[k])[1:m],
                              cols = randperm(rng, sizes[l])[1:m],
                              ξ = draw(m; complex = complexξ)))
        end
    end
    data = (sizes = sizes, fields = fields, c = draw(), b = natural(),
            bRows = rows ? draw(L.nR) : nothing,
            D = draw(L.N), DRows = rows ? draw(L.nR) : nothing,
            offsets = [(d = draw(L.N), o = natural()) for _ in 1:2],
            offsetsRows = rows ? [(d = draw(L.nR), o = draw(L.nR))] : nothing,
            groups = groups, groupsRows = groupsRows, couplings = couplings)
    rules || return data
    ruleParts = []
    for (candidates, complexData) in ((complexBlocks, true),
                                      (realBlocks, false))
        isempty(candidates) && continue
        b = rand(rng, candidates)
        n, r = sizes[b], rand(rng, 2:3)
        # A real rule on a complex block a quarter of the time.
        complexPorts = complexData && rand(rng) < 0.75
        Θ = zeros(complexData ? Complex{T} : T, n, r, r)
        for i in 1:n, j in 1:r, l in j:r
            if j == l
                Θ[i, j, j] = draw()
            else
                v = draw(; complex = complexData)
                Θ[i, j, l], Θ[i, l, j] = v, conj(v)
            end
        end
        improperPart = nothing
        if complexData && improper
            improperPart = zeros(Complex{T}, n, r, r)
            for i in 1:n, j in 1:r, l in j:r
                improperPart[i, j, l] = improperPart[i, l, j] =
                    draw(; complex = true)
            end
        end
        push!(ruleParts, (block = b, Θ = Θ,
                          L = [draw(n, n; complex = complexPorts) ./ sqrt(n)
                               for _ in 2:r], K = improperPart))
    end
    ruleBlocks = [rule.block for rule in ruleParts]
    portCouplings = []
    for rule in ruleParts, other in 1:K
        other in ruleBlocks && continue
        m = rand(rng, 1:min(sizes[rule.block], sizes[other]))
        complexξ = :complex in (fields[rule.block], fields[other]) ||
                   invisible
        push!(portCouplings, (k = rule.block, l = other,
                              rows = randperm(rng, sizes[rule.block])[1:m],
                              cols = randperm(rng, sizes[other])[1:m],
                              ξ = draw(m; complex = complexξ),
                              ports = (rand(rng, 2:(1 + length(rule.L))), 1)))
    end
    return merge(data, (rules = ruleParts,
                        couplings = vcat(couplings, portCouplings)))
end

# =============================================================================
# The self-check
# =============================================================================

# The largest error of Q̂, by polarization and by the direct route, against
# the realified entries derived by hand for a real–complex coupling, in
# both orientations, with real and with complex ξ. Block 1 is real (rows
# 1, 2) and block 2 complex (its coordinate 1 at rows 3, 4); the coupling
# joins real coordinate 2 (Q̂'s index 3) and complex coordinate 1 (indices
# 4, 5). With r the real and z = s + it the complex coordinate:
#   real k, complex l:   −2 Re(r ξ z) = −2r(Re ξ s − Im ξ t),
#                        Q̂[3, 4] = −Re ξ, Q̂[3, 5] = +Im ξ;
#   complex k, real l:   −2 Re(z̄ ξ r) = −2r(Re ξ s + Im ξ t),
#                        Q̂[4, 3] = −Re ξ, Q̂[5, 3] = −Im ξ;
# with their mirrors, every other entry zero. For ξ = 3/4 − i/2 these are
# (−3/4, −1/2) and (−3/4, +1/2); for ξ = 3/4, (−3/4, 0) both ways.
function couplingEntriesError()::BigFloat
    cases = ((0.75, :realFirst, -0.75, 0.0),
             (0.75 - 0.5im, :realFirst, -0.75, -0.5),
             (0.75, :complexFirst, -0.75, 0.0),
             (0.75 - 0.5im, :complexFirst, -0.75, 0.5))
    worst = zero(BigFloat)
    for (ξ, orientation, reEntry, imEntry) in cases
        coupling = orientation == :realFirst ?
                   (k = 1, l = 2, rows = [2], cols = [1], ξ = [ξ]) :
                   (k = 2, l = 1, rows = [1], cols = [2], ξ = [ξ])
        data = (sizes = [2, 2], fields = [:real, :complex],
                couplings = [coupling])
        expected = zeros(BigFloat, 7, 7)
        expected[3, 4] = expected[4, 3] = reEntry
        expected[3, 5] = expected[5, 3] = imEntry
        Q = polarize(y -> mixedValueAt(data, mixedLayout(data), y), 6)
        Q₂, _ = directMixed(data)
        worst = max(worst, maximum(abs, Q - expected),
                    maximum(abs, Q₂ - expected))
    end
    return worst
end

# The self-check, in BigFloat at 256 bits. For every seed, on five random
# instances (mixed data with parts on rows, in Float64 and in BigFloat with
# bits beyond Float64's; mixed data with the invisible parts; all-real
# data; all-complex data in coordinates):
#   (a) Q̂ by polarization equals the direct route's to 1e-60 of the largest
#       magnitude (exactly on Float64 data, whose products of three values
#       and their sums 256 bits hold; to rounding on the wider data), and
#       the magnitudes bound the direct route's entries;
#   (b) Q̂ is symmetric, and the direct route's is to 1e-60;
#   (c) x̂ᵀQ̂x̂ is mixedValue at random points, Float64 and Float32, to 1e-60
#       of x̂'s magnitudes |x̂|ᵀM|x̂|;
#   (d) on the all-complex instance, the eigenvalues of
#       A_R = −Q̂[2:end, 2:end] are those of A (complexQuadraticPart), each
#       twice, to 1e-60 of A's largest;
# and once (e), the entries of a real–complex coupling (couplingEntriesError)
# to 1e-60. Prints the largest error of each check, fails naming the seed
# and the instance where one exceeds its tolerance, and returns the
# largest errors.
function checkMixedReference(; seeds = 1:20, verbose::Bool = true)
    setprecision(BigFloat, 256) do
        tolerance = big"1e-60"
        worst = Dict(check => zero(BigFloat) for check in
                     (:a, :aWide, :bound, :b, :c, :d, :e))
        failures = String[]
        function record!(check, value, label)
            worst[check] = max(worst[check], value)
            value ≤ tolerance || push!(failures,
                "($check) $label: $(Float64(value))")
            return nothing
        end
        instances = 0
        for seed in seeds
            rng = Xoshiro(seed)
            cases = (
                "mixed" => randomMixedData(rng),
                "wide" => randomMixedData(rng; T = BigFloat),
                "invisible" => randomMixedData(rng; invisible = true),
                "real" => randomMixedData(rng;
                    fields = fill(:real, rand(rng, 2:4))),
                "complex" => randomMixedData(rng; rows = false,
                    fields = fill(:complex, rand(rng, 2:4))),
                "rules" => randomMixedData(rng; rules = true),
                "complex rules" => randomMixedData(rng; rows = false,
                    fields = fill(:complex, rand(rng, 2:4)), rules = true,
                    improper = false))
            for (name, data) in cases
                label = "seed $seed, $name"
                instances += 1
                Q = polarize(y -> mixedValueAt(data, mixedLayout(data), y),
                             mixedLayout(data).nR)
                Q₂, M = directMixed(data)
                denseMixed(data)                # whose check must pass
                scale = maximum(M)
                record!(name == "wide" ? :aWide : :a,
                        maximum(abs, Q - Q₂) / scale, label)
                record!(:bound, maximum(max.(abs.(Q₂) - M, 0)) / scale, label)
                record!(:b, Q == Q' ? maximum(abs, Q₂ - Q₂') / scale :
                                      big(Inf), label)
                nR = size(Q, 1) - 1
                for xR in (randn(rng, nR), randn(rng, Float32, nR))
                    x̂ = vcat(one(BigFloat), BigFloat.(xR))
                    gap = abs(dot(x̂, Q * x̂) - mixedValue(data, xR))
                    record!(:c, gap / dot(abs.(x̂), M * abs.(x̂)), label)
                end
                if name in ("complex", "complex rules")
                    λ = jacobiEigenvalues(complexQuadraticPart(data))
                    λR = jacobiEigenvalues(-Q[2:end, 2:end])
                    twice = sort(vcat(λ, λ))
                    record!(:d, maximum(abs, λR - twice) / maximum(abs, λ),
                            label)
                end
            end
        end
        record!(:e, couplingEntriesError(), "coupling entries")
        if verbose
            # x to two digits, as m.me±e.
            function brief(x)
                iszero(x) && return "0"
                e = floor(Int, log10(abs(Float64(x))))
                m = round(Float64(x) / 10.0^e; digits = 1)
                abs(m) ≥ 10 && ((m, e) = (m / 10, e + 1))
                return "$(m)e$(e)"
            end
            table = (
                ("(a) polarization, direct route", "max |Q̂ − Q̂₂| / max M",
                 :a),
                ("    the same, BigFloat data", "max |Q̂ − Q̂₂| / max M",
                 :aWide),
                ("    magnitudes bound entries", "max (|Q̂₂| − M)₊ / max M",
                 :bound),
                ("(b) Q̂ symmetric; direct route", "max |Q̂₂ − Q̂₂ᵀ| / max M",
                 :b),
                ("(c) x̂ᵀQ̂x̂ against mixedValue", "max |error| / |x̂|ᵀM|x̂|",
                 :c),
                ("(d) all-complex spectra",
                 "max |λ(A_R) − λ(A) twice| / max |λ(A)|", :d),
                ("(e) real–complex coupling", "max |error|", :e))
            println("mixedReference self-check: BigFloat at 256 bits, ",
                    "seeds $seeds, $instances instances")
            for (what, measure, check) in table
                println(rpad(what, 32), rpad(measure, 40),
                        brief(worst[check]))
            end
            println(isempty(failures) ? "all checks pass (tolerance 1e-60)" :
                    "FAILURES:\n" * join(failures, "\n"))
        end
        isempty(failures) ||
            error("checkMixedReference: $(length(failures)) failures")
        return (; (check => Float64(value) for (check, value) in worst)...)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    checkMixedReference()
end
