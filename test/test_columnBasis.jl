# The factored part on a rough basis of its columns (src/solve/columnBasis.jl;
# developer notes §6, "The columns' basis"), on which every solve and definite
# check runs: factor groups whose columns are dependent, or nearly so, alone,
# beside equalities and from point to point of a Lagrangian, against the
# exact references. The data are whole numbers, so that the dependence is
# exact in every element type, and the columns are stiff, ‖u‖² about 10¹³
# beside a diagonal in [1, 2], so that a solve on them as they are is wrong
# by up to that times its rounding. Helpers (rnd, BACKENDS, exactSystem,
# heldReference, denseHomogeneous, …) come from helpers.jl.

using Quadratics: DiagonalFamily, Equalities, Lagrangian, ProductFamily,
    ScalarConstraint, SolveSetup, assemble!, certificates, holdsBasis, moments,
    multipliers, quadratic, setMultipliers!

# -----------------------------------------------------------------------------
# Instances
# -----------------------------------------------------------------------------

# The debugging tier runs every combination of columns and cores, the
# standard one an exact dependence and a near one under a dense core.
const DEPENDENT_COLUMNS = DEBUGGING ?
    (:twice, :opposite, :sum, :several, :parts, :zeros, :near, :close,
     :nearSum) : (:sum, :near)
const CORE_KINDS = DEBUGGING ? (:even, :spread, :dense) : (:dense,)

# Whole numbers up to 2²⁰, a complex type's in both parts.
whole(rng, T, n) =
    T <: Complex ? T.(complex.(rand(rng, 1:2^20, n), rand(rng, 1:2^20, n))) :
                   T.(rand(rng, 1:2^20, n))

# The columns of a group by what depends on what, and how many of them are
# apart from each other.
function dependentColumns(name, rng, T, n)
    s, s₂, v = whole(rng, T, n), whole(rng, T, n), whole(rng, T, n)
    upper = (1:n) .<= n ÷ 2
    name === :twice && return hcat(s, s), 1
    name === :opposite && return hcat(s, -s), 1
    name === :sum && return hcat(s, s₂, s .+ s₂), 2
    name === :several &&
        return hcat(s, s₂, s .+ s₂, s .- s₂, 2 .* s), 2
    name === :parts && return hcat(s .* upper, s .* .!upper, s), 2
    name === :zeros && return hcat(s, zero(s), v, s), 2
    name === :near && return hcat(s, s .+ v ./ 2^30), 2
    name === :close && return hcat(s, s .+ v ./ 2^10), 2
    name === :nearSum && return hcat(s, s₂, s .+ s₂ .+ v ./ 2^20), 3
    name === :apart && return hcat(s, s₂), 2
    error("no columns $name")
end

# A group's core: its values within a factor of ten of each other or within
# 10^±5, or a dense one, Hermitian and definite.
function coreOf(kind, rng, T, r)
    kind === :dense || return Matrix{T}(Diagonal(
        10 .^ (kind === :spread ? 10 .* rand(rng, r) .- 5 : rand(rng, r))))
    G = rnd(rng, T, r, r)
    return G * G' + I
end

# −(x − o)ᴴD(x − o) + 2Re(bᴴx) − (Uᴴx + β)ᴴC(Uᴴx + β), the offsets β of a
# point's size that no point meets all at once; `equalities` beside it.
function groupQuadratic(rng, T, U, C; equalities = nothing, options...)
    n, r = size(U)
    β = T.([-sum(U[:, j]) / 2 * (1 + randn(rng) / 5) for j in 1:r])
    group = LowRank(U, β, C)
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(real(T).(1 .+ rand(rng, n))),
                        lowRank = equalities === nothing ? group :
                                  LowRank[group, equalities], options...)
end

# Set a slot's multipliers and assemble it.
function placeAt!(L, evalSlot, λ)
    setMultipliers!(L, evalSlot, [λ; zeros(length(multipliers(L, 1)) -
                                           length(λ))])
    return assemble!(L, evalSlot)
end

# Whether two quadratics are the same function to `tol` roundings of the
# terms of `q`, entry by entry of their homogeneous matrices, the constant's
# with the terms of `p`, whose offsets may be large where a core value is
# small; with the reference `ref` (`heldReference`), on its S, in a basis of
# S's homogeneous vectors.
function sameFunction(p, q, T, ref = nothing; tol = 100)
    allowed = tol * ε(T)
    return exactly(T) do
        P, terms = denseHomogeneous(p)
        Q, M = denseHomogeneous(q)
        M[1, 1] += terms[1, 1]
        ref === nothing && return all(abs.(P .- Q) .<= allowed .* M)
        basis = hcat([1; onS(ref)], [zeros(1, size(ref.Z, 2)); ref.Z])
        return all(abs.(basis' * (P .- Q) * basis) .<=
                   allowed .* (abs.(basis)' * M * abs.(basis)))
    end
end

# Conjugate gradients down to the rounding of their residual, not to the
# default tolerance: the tests are of how the stiff columns are held.
iterating(T; options...) =
    ConjugateGradient(T; tolerance = 10 * ε(T), options...)

# What a method's converged solution of q may be off by: a few roundings by
# the direct solve, whatever the columns' stiffness, and by conjugate
# gradients (`iterating`) too where they hold every stiff direction; where
# they hold none (below their `stiffness`, high in the wide types), their
# residual's resolution, ε‖A‖ beside a diagonal of at least one.
allowance(q, solved, T) =
    solved.iterations > 1 && !haskey(solved.details, :stiffColumns) ?
    100 * ε(T) * normBound(q) : 1e4 * ε(T)

# Whether column u is v times a power of two, exactly: a basis's columns are
# at norms in [1/2, 1).
function scaledCopy(u, v)
    k = exponent(norm(u)) - exponent(norm(v))
    return any(e -> u == v .* real(eltype(v))(2)^e, k-1:k+1)
end

# The least distance of a unit column to the span of the others.
function apartness(U)
    V = U ./ sqrt.(sum(abs2, U; dims = 1))
    size(V, 2) == 1 && return 1.0
    return minimum(axes(V, 2)) do j
        others = V[:, setdiff(axes(V, 2), j)]
        Float64(norm(V[:, j] .- others * (qr(others) \ V[:, j])))
    end
end

# -----------------------------------------------------------------------------
# The basis
# -----------------------------------------------------------------------------

@testset "a group's columns on their basis: the same function, columns \
          apart from each other, those kept exact ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    n = 12
    for name in DEPENDENT_COLUMNS, core in CORE_KINDS
        rng = Xoshiro(1)
        U, rank = dependentColumns(name, rng, T, n)
        q = B.to(groupQuadratic(rng, T, U, coreOf(core, rng, T, size(U, 2))))
        p = Quadratics._onColumnBasis(q)
        @test sameFunction(p, q, T)
        group = only(p.lowRank)
        @test group.U isa B.array && size(group.U, 2) == rank
        @test apartness(big.(Array(group.U))) > 1 / 8
        # Nothing is left to fold.
        @test Quadratics._onColumnBasis(p) === p
        # Without offsets the columns kept are the group's own, exactly, but
        # for powers of two, which bring their norms into [1/2, 1).
        bare = B.to(Quadratic{T}(n; D = q.D, lowRank = LowRank(
            U, zeros(T, size(U, 2)), Array(only(q.lowRank).C))))
        kept = Array(only(Quadratics._onColumnBasis(bare).lowRank).U)
        exact = count(u -> any(v -> scaledCopy(u, v),
                               filter(!iszero, eachcol(U))), eachcol(kept))
        @test exact == (name === :nearSum ? 2 : name in (:near, :close) ? 1 :
                        rank)
        @test all(u -> 0.49 < norm(u) < 1.01, eachcol(kept))
    end
    # A quadratic with nothing near is returned as it is; so are a group of
    # one column, an equality group and a group that is not finite.
    rng = Xoshiro(2)
    U, _ = dependentColumns(:apart, rng, T, n)
    apart = B.to(groupQuadratic(rng, T, U, coreOf(:even, rng, T, 2)))
    @test Quadratics._onColumnBasis(apart) === apart
    s = U[:, 1]
    for group in (LowRank(s, T(1)), Equalities(U, zeros(T, 2)),
                  LowRank(hcat(s, s) .* T(Inf), zeros(T, 2),
                          Matrix{T}(I, 2, 2)))
        plain = B.to(Quadratic{T}(n; lowRank = group))
        @test Quadratics._onColumnBasis(plain) === plain
    end
end

@testset "what a column's multiple rounds off, taken from another \
          ($(B.name), $T)" for B in BACKENDS,
        T in filter(T -> !(real(T) <: BigFloat), precisionTypes(B))
    # h − ur and what it loses add up to the exact value to twice the
    # precision where they cancel, on every device: a GPU's assembler fuses a
    # bare product with the sum it enters, and rounds once where the host
    # rounds twice.
    # (Thirds, so that the numbers fill a wide type too.)
    rng = Xoshiro(20)
    u, r = rnd(rng, T, 200) ./ 3, rnd(rng, T, 200) ./ 3
    h = u .* r .+ rnd(rng, T, 200) ./ 2^20
    parts = B.to.((h, u, r))
    kept = big.(Array(Quadratics._fusedSubtract.(parts...)))
    lost = big.(Array(Quadratics._lostTo.(parts...)))
    exact = big.(h) .- big.(u) .* big.(r)
    @test all(abs.(kept .+ lost .- exact) .<=
              10 * ε(T)^2 .* (abs.(h) .+ abs.(u .* r)))
    @test !all(iszero, lost)
end

@testset "a column in the span of others leaves as their multiples, and one \
          in it to its rounding stays as what is left ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # Combinations of columns of lengths within 2^4 and near each other in
    # pairs, whose Gram matrix loses digits that the corrections from what the
    # coefficients leave give back: exact ones leave, and what rounding adds
    # to the others is a column of about ε of theirs. Either way a column is
    # what the basis says of it to the rounding of its coefficients, along the
    # basis's columns; off their span, to ε of what is left of it, far below ε
    # of the column itself.
    rng = Xoshiro(21)
    n, r, count = 40, 12, 4
    V = reshape(T <: Complex ? T.(complex.(rand(rng, 1:2^8, n * r),
                                           rand(rng, 1:2^8, n * r))) :
                               T.(rand(rng, 1:2^8, n * r)), n, r)
    V[:, 2:2:r] .= 8 .* V[:, 1:2:r] .+ V[:, 2:2:r]
    V .*= real(T).(exp2.(rand(rng, 0:4, 1, r)))
    exact = V * T.(rand(rng, -3:3, r, count))
    rounded = T.(big.(V) * big.(rnd(rng, T, r, count) ./ 3))
    for (added, stays) in ((exact, 0), (rounded, count))
        U = hcat(V, added)
        C = Matrix{T}(Diagonal(T[fill(2^20, r); ones(count)]))
        basis = Quadratics._madeBasis(B.to(U), U' * U, C, zeros(T, r + count))
        kept = findall(<=(r), basis.own)
        @test length(kept) == r && length(basis.own) == r + stays
        lengths, sizes, missed, off = exactly(T) do
            U′ = big.(Array(Quadratics._basisColumns(B.to(U), basis)))
            lengths = norm.(eachcol(U′))
            missed = big.(U) .- U′ * big.(basis.R)
            V′ = U′ ./ lengths'
            lengths, norm.(eachcol(U)), missed, missed .- V′ * (V′ \ missed)
        end
        @test all(norm.(eachcol(missed)) .<=
                  ε(T) .* (abs.(basis.R)' * lengths))
        left = [a for a in eachindex(basis.own) if basis.rest[a] > 0]
        @test all(norm.(eachcol(off)) .<=
                  ε(T) .* (abs.(basis.R[left, :])' * lengths[left] .+
                           sqrt(ε(T)) .* sizes))
        @test all(a -> basis.own[a] <= r ||
                       lengths[a] <= ε(T) * sizes[basis.own[a]], left)
    end
    # A column that a near one has no part of has no coefficient in it, beside
    # the rounding of the near one's remainder: they stay apart in the core.
    s, v, w = eachcol(rnd(rng, T, n, 3))
    w = T.(w .- big.(hcat(s, v)) * (big.(hcat(s, v)) \ big.(w)))
    U = hcat(s, w, s .+ v ./ 2^6)
    basis = Quadratics._madeBasis(B.to(U), U' * U,
                                  Matrix{T}(Diagonal(T[2^20, 2^10, 1])),
                                  zeros(T, 3))
    @test basis.own == 1:3 && basis.rest == [0, 0, 1] &&
          !iszero(basis.R[1, 3]) && iszero(basis.R[2, 3])
    # One that is two others' sum to its rounding stands on those two alone,
    # and so joins no others in the core: what its rounding has along the
    # rest is left in its remainder.
    U = rnd(rng, T, n, r)
    U = hcat(U, (U[:, 2] .+ U[:, 5]) ./ 3)
    C = Matrix{T}(Diagonal(T[fill(2^10, r); 1]))
    basis = Quadratics._madeBasis(B.to(U), U' * U, C, zeros(T, r + 1))
    @test sort(basis.own[findall(!iszero, basis.R[:, end])]) == [2, 5, r + 1]
    core = first(Quadratics._coreOnBasis(basis, C, 100 * ε(T)))
    @test sort(length.(Quadratics._coreComponents(core))) ==
          [fill(1, r - 2); 3]
end

@testset "columns alike in stiffness are taken by their distance, whatever \
          order they come in ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Three columns of one stiffness on blocks of rows of their own, and a
    # heavy one a = 4v₁ + 3v₂ + v₃: beside it v₃ is the farthest from the
    # span of those taken, then v₂, and v₁ leaves, where the first two as
    # they came would stay, with a at a fifth of its length from their span.
    # With a = 6v₁ + 5v₂ + 5v₃ the three are within an eighth of each other's
    # distance, and it is still v₁ that leaves.
    n = 12
    v = [T[2^10 * (i in rows) for i in 1:n] for rows in (1:4, 5:8, 9:12)]
    C = Matrix{T}(Diagonal(T[2^20, 1, 1, 1]))
    for (shares, apart) in (((4, 3, 1), 3 / 4), ((6, 5, 5), 3 / 5)),
        family in ([1, 2, 3], [3, 1, 2], [2, 3, 1])

        a = shares[1] .* v[1] .+ shares[2] .* v[2] .+ shares[3] .* v[3]
        U = hcat(a, v[family]...)
        basis = Quadratics._madeBasis(B.to(U), U' * U, C, zeros(T, 4))
        @test all(iszero, basis.rest)
        @test sort(basis.own) == [1; 1 .+ findall(in((2, 3)), family)]
        @test apartness(big.(U[:, basis.own])) > apart
    end
    # The runs of columns alike: within 16 of their first one's stiffness.
    @test Quadratics._alikeRuns([Inf, Inf, 100.0, 10.0, 1.0, 0.5, 0.0, 0.0]) ==
          [1:2, 3:4, 5:6, 7:8]
    @test isempty(Quadratics._alikeRuns(Float64[]))
end

@testset "what a column folded again puts on a soft one is right to its own \
          rounding ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # c = a + b/16 + v, exactly, a, c and b ever less stiff and v short and
    # soft, though not beside what is left of c: c is folded onto a, what is
    # left onto b, and then onto v, beside which the first remainder's
    # rounding is large.
    rng = Xoshiro(23)
    n = 12
    digits(scale) = T <: Complex ?
                    T.(complex.(rand(rng, -16:16, n),
                                rand(rng, -16:16, n))) .* real(T)(scale) :
                    T.(rand(rng, -16:16, n)) .* real(T)(scale)
    a, b, v = digits(1 / 16), digits(1 / 16), digits(1 / 2^20)
    U = hcat(a, b, v, a .+ b ./ 16 .+ v)
    core = Matrix{T}(Diagonal(T[2^30, 2^22, 2^28, 2^26]))
    basis = Quadratics._madeBasis(B.to(U), U' * U, core, zeros(T, 4))
    @test basis.own == 1:3 && all(iszero, basis.rest)
    @test all(abs.(basis.R[:, 4] .- T[1, 1 // 16, 1]) .<=
              4 * ε(T) .* [1, 1 / 16, 1])
    q = B.to(groupQuadratic(rng, T, U, core))
    λ = exactly(() -> exactEigen(q)[1][1], T)
    checked = definiteCheck(q)
    allowed = 2 * ε(T) * max(λ, 2)
    @test checked.bracket[1] - allowed <= λ <= checked.bracket[2] + allowed
end

@testset "columns that agree to their rounding keep what is left of them \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A pair, and a sum beside its parts, a few roundings off dependent, with
    # stiffness 10⁵ to 10¹⁰ times the diagonal: where their offsets disagree
    # the solution moves by that many roundings times how far apart they are.
    n = 10
    for apart in (1 / 2, 4, 50), agree in (true, false),
        several in (false, true)

        rng = Xoshiro(24)
        s, s₂ = whole(rng, T, n), whole(rng, T, n)
        near = several ? s .+ s₂ : s
        off = near .* (1 .+ T.(apart * ε(T) .* randn(rng, n)))
        U = several ? hcat(s, s₂, off) : hcat(s, off)
        r = size(U, 2)
        β = T.(-vec(sum(U; dims = 1)) ./ 2)
        agree || (β[end] *= T(1 + 1 // 8))
        stiff = (real(T) === Float32 ? 1e5 : 1e10) / Float64(norm(s))^2
        q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                              D = Diagonal(real(T).(1 .+ rand(rng, n))),
                              lowRank = LowRank(U, β, Matrix{T}(Diagonal(
                                  T.(stiff .* (1:r)))))))
        x, λ = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, exactEigen(q)[1][1]
        end
        @test relativeError(solve(q).x, x) <= 1e3 * ε(T)
        checked = definiteCheck(q)
        allowed = 4 * ε(T) * max(λ, 2)
        @test checked.bracket[1] - allowed <= λ <=
              checked.bracket[2] + allowed
    end
end

@testset "a group's columns and core of far scales stay in a type's range \
          ($(B.name), $T)" for B in BACKENDS,
        T in filter(T -> real(T) in (Float32, Float64), B.eltypes)
    # A long pair with a small core and a short column with a large one, each
    # no stiffer than 2²⁰: by the largest entries alone the group lies beyond
    # what the direct methods hold unscaled, as a slot's solves do, but not by
    # what is of A.
    rng = Xoshiro(25)
    n, k = 10, Quadratics._rangeLimit(real(T)) ÷ 8
    s, v = whole(rng, T, n), whole(rng, T, n)
    scale(e) = real(T)(2)^e
    U = hcat(s, 2 .* s, v .* scale(-2k)) .* scale(k - 20)
    C = Matrix{T}(Diagonal(T[scale(-2k + 20), scale(-2k + 20),
                             scale(2k + 20)]))
    q = groupQuadratic(rng, T, U, C)
    @test Quadratics._rangeExponent(B.to(q)) === nothing
    L = Lagrangian(B.to(q), [DiagonalFamily(ones(T, n), zeros(T, n),
                                            ones(T, n); label = :equality)];
                   multipliers = [1.0])
    placeAt!(L, 1, [1.0])
    solve!(L, 1; setup = SolveSetup())
    x = exactly(T) do
        A, rhs = exactSystem(quadratic(L, 1))
        A \ rhs
    end
    @test relativeError(moments(L, 1)[1], x) <= 1e3 * ε(T)
end

@testset "columns whose squares leave a type's range ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    RealT = real(T)
    rng = Xoshiro(26)
    scale(e) = ldexp(one(RealT), e)
    least = -exponent(nextfloat(zero(RealT)))
    # A product with a tiny left side near its right one, which takes nothing
    # of A: the sum of its squares holds no digit, and the passes folded one
    # of the two onto the other again and again, without end.
    n = 30
    b = ones(T, n)
    for t in RealT[0.1, 0.3, 1], _ in 1:(DEBUGGING ? 10 : 5)
        u = rnd(rng, T, n)
        v = (u .+ t .* rnd(rng, T, n)) .* scale(-(least ÷ 2) - 2)
        q = B.to(Quadratic{T}(n; b, D = Diagonal(fill(RealT(3), n)),
                              lowRank = LowRank([v u], zeros(T, 2),
                                                T[0 1//2; 1//2 0])))
        @test Quadratics._rangeExponent(q; light = false) === nothing
        @test relativeError(solve(q).x, big.(b) ./ 3) <= 10 * ε(T)
    end
    # 2ᵈ(I + 3xxᴴ − 2yyᴴ + zzᴴ), x at 2ᵃ and y and z at 2ᵇ with cores that
    # bring them back: rescaled by one power of two for all of the group, or
    # unscaled, within the range by its largest entries, y and z lost their
    # squares and A its negative eigenvalue.
    n = 6
    x, y, z = (rnd(rng, T, n) for _ in 1:3)
    half, top = Quadratics._rangeLimit(RealT) ÷ 2, exponent(floatmax(RealT))
    for (d, a, b) in ((0, least ÷ 4, -(least ÷ 4)),
                      (-half, -half, -(half + top - 1) ÷ 2))
        q = B.to(Quadratic{T}(
            n; b = ones(T, n) .* scale(d), D = Diagonal(fill(scale(d), n)),
            lowRank = LowRank(hcat(x .* scale(a), y .* scale(b),
                                   z .* scale(b)), zeros(T, 3),
                              Matrix{T}(Diagonal([3 * scale(d - 2a),
                                                  -2 * scale(d - 2b),
                                                  scale(d - 2b)])))))
        x̂, λ = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, exactEigen(q)[1]
        end
        r, checked = solve(q), definiteCheck(q)
        allowed = 4 * ε(T) * maximum(abs, λ)
        @test relativeError(r.x, x̂) <= 1e3 * ε(T)
        @test r.negativeCount == checked.negativeCount == count(<(0), λ) == 1
        @test checked.bracket[1] - allowed <= λ[1] <=
              checked.bracket[2] + allowed
    end
end

@testset "a program is the same in any units of its columns, bit for bit \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # Columns brought by powers of two to lengths that lie apart by most of
    # the type's range, with their offsets, the inverse powers on their
    # cores; an equality's too, whose scale is its caller's.
    rng, R = Xoshiro(29), real(T)
    top = exponent(floatmax(R)) ÷ 2 - 20
    one_(U) = U ./ R(2) .^ exponent.(maximum(Quadratics._largerPart, U;
                                             dims = 1))
    s, v = whole(rng, T, 7), whole(rng, T, 7)
    stiff = one_(hcat(s, s .+ v ./ 2^10, v))
    soft, held = one_(rnd(rng, T, 12, 2)), one_(rnd(rng, T, 5, 1))
    M = rnd(rng, T, 3, 3)
    b, D = rnd(rng, T, 12), Diagonal(R.(1 .+ rand(rng, 12)))
    function inUnits(k, l, m)
        group(U, β, C, k, support) = LowRank(
            U .* R(2) .^ k', β .* R(2) .^ k,
            C .* R(2) .^ (-k) .* R(2) .^ (-k'); support)
        return B.to(Quadratic{T}(12; b, D, blockSizes = [3, 4, 5],
            lowRank = LowRank[
                group(stiff, T[1, -2, 3], 1000 .* (M * M' + I), k, [1, 2]),
                group(soft, T[0, 1], T[1 1//4; 1//4 -1//8], l, [1, 2, 3]),
                Equalities(held .* R(2) .^ m', T[1 // 2] .* R(2) .^ m;
                           support = [3])]))
    end
    q = inUnits([0, 0, 0], [0, 0], [0])
    others = [inUnits([top, -top, 0], [-top, 5], [top]),
              inUnits([0, 0, 0], [top, top], [-top]),
              inUnits([-top, -top, -top], [0, 0], [0])]
    @test Quadratics._evenColumns(q) === q
    W = B.to(rnd(rng, T, 12, 2))
    for f in (q -> solve(q), q -> solve(q, W),
              q -> solve(q; method = ConjugateGradient(T)),
              q -> definiteCheck(q),
              q -> definiteCheck(q; method = InertiaCount(T)))
        of(r) = r isa EigenResult ?
                (r.λ, r.w === nothing ? r.w : Array(r.w), r.bracket,
                 r.negativeCount, r.status) :
                (Array(r.x), r.residual, r.negativeCount, r.status)
        @test all(isequal(of(f(q)), of(f(other))) for other in others)
    end
end

@testset "columns whose lengths lie far apart, or far from one \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # Each of these was wrong, threw or did not end while the columns were
    # brought to their basis at their own lengths, or each group's scales
    # were those of its heaviest column or its largest core's entry.
    R = real(T)
    p, top = precision(R), exponent(floatmax(R))
    two(e) = ldexp(one(R), e)
    diagonal(values...) = Matrix{T}(Diagonal(collect(T, values)))
    group(U, C, β = zeros(T, size(U, 2)); support = nothing) =
        LowRank(Matrix{T}(U), T.(β), C; support)
    program(b, d, groups; options...) = Quadratic{T}(
        length(b); b = T.(b), D = Diagonal(fill(R(d), length(b))),
        lowRank = groups, options...)
    down = top ÷ 2 + 2
    # A light column beside a heavy one: its core on a column of one is under
    # the range and its offset at the end of it, or beyond, and what the
    # offset puts on x, 1/8, was lost.
    light(heavy, off) = program(
        [1, 1], 1, group([1 0; 0 two(-down)], diagonal(two(heavy), 1),
                         [0, two(off)]))
    # Two of a group's columns that near each other, their squares under the
    # range, and heavy cores of opposite signs.
    near(e, t, core, d) = program(
        [0, two(d)], two(d), group([two(e) two(e); 0 t * two(e)],
                                   diagonal(two(core), -two(core))))
    # A zero column with the heaviest core that the type has, alone and
    # with an offset that its coupling puts on the other column.
    besideZero(C, β) = program(
        [1, 2, 3] .* two(-top ÷ 2 - 10), two(-top ÷ 2 - 10),
        group([two(-top ÷ 2) 0; -two(-top ÷ 2) 0; two(-top ÷ 2 - 1) 0],
              Matrix{T}(C .* two(top)), β))
    # The groups' columns further apart than the digits of a small system.
    apart(e, order) = program(
        [1, 1, 1], 1,
        LowRank[group([0.7 0.1; 0.2 0.9] .* two(e),
                      diagonal(0.4 * two(-2e), 0.9 * two(-2e));
                      support = [1, 2]),
                group([0.9;;], diagonal(0.3); support = [1]),
                group([0.6; 0.5;;], diagonal(0.9); support = [1, 3])][order];
        blockSizes = [1, 1, 1])
    # No diagonal, and a heavy column of a zero core beside a light pair.
    pair(e, f, heavy, core) = program(
        [1, 2] .* two(e + f + core), 0,
        group(R[1.3 0.2 1; 0.1 1.7 0] .* [two(e) two(f) two(heavy)],
              T[0 1 0; 1 0 0; 0 0 0] .* two(core)))
    # Two columns near each other with a stiff product, and a third with an
    # offset: decomposed at once, for the force of that offset or for none,
    # the two lost what tells them apart (λ_min is about 1/2 by it).
    w = two(-(p + 10) ÷ 2)
    product(e) = two(-e) / w^2
    beside(e, third, core, offset) = program(
        [1, 2, 3], 1,
        group(R[1 1 0; 1/3 1/3 1; 0 w 1] .* [two(e) 1 two(third)],
              T[0 product(e) 0; product(e) 0 0; 0 0 core], [0, 0, offset]))
    # Three columns near each other whose squares have a few bits: the
    # passes over them went on without end, or left a column of zeros.
    short(U) = program(ones(size(U, 1)), 1,
                       group(U .* two(-(top + p) ÷ 2), diagonal(1, 1, 1)))
    programs = [
        "a light column" => light(2top ÷ 5, down - 3),
        "a light column beyond the range" => light(3top ÷ 4, down - 3),
        "an offset beyond the range" => light(2top ÷ 5, down + 1),
        "near columns" => near(-top ÷ 2 - 9, 1 / 8, top - 3, 24 - 2p),
        "near columns, a remainder" =>
            near(-3top ÷ 7, two(-p + 4), top - 3, 24 - 2p),
        "a zero column" => besideZero([1 0; 0 1], [0, 0]),
        "a zero column's offset" => besideZero([1 1//2; 1//2 1],
                                               [0, two(-top ÷ 2)]),
        "groups apart" => apart(-2p - 14, [1, 2, 3]),
        "groups apart, the light one last" => apart(-2p - 14, [2, 3, 1]),
        "groups at the digits" => apart(-p - 1, [1, 2, 3]),
        "a heavy column without a core" =>
            pair(-top ÷ 10, -top ÷ 8, top ÷ 2 - 10, 20),
        "an offset without a core" => beside(p + 9, 0, 0, 1),
        "a force beside near columns" => beside(0, -down, 1, two(down - 3)),
        "short columns" => short([1.4081 0.19665 -0.11424;
                                  1.771 0.56098 0.5075;
                                  -1.6918 -0.47383 -0.326]),
        "short columns in two rows" => short([0.31169 3.9267 0.26555;
                                              -0.27891 -7.1055 -0.26871])]
    for (name, given) in programs
        q = B.to(given)
        W = T[1 0; 0 1; ones(T, q.n - 2, 2)]
        x, Y, values = setprecision(BigFloat, 8top) do
            ref = heldReference(q)
            onS(ref), fieldsOnS(ref, W), ref.values
        end
        solved, fields, checked = solve(q), solve(q, B.to(W)), definiteCheck(q)
        negatives, λ = count(<(0), values), values[1]
        largest = maximum(abs, values)
        @testset "$name" begin
            @test relativeError(solved.x, x) <= 1e3 * ε(T)
            @test relativeError(fields.x, Y) <= 1e3 * ε(T)
            @test solved.negativeCount == checked.negativeCount == negatives
            @test definiteCheck(q; method = InertiaCount(T)).status ===
                  (negatives > 0 ? :notConcave : :definite)
            @test checked.bracket[1] - 8 * ε(T) * largest <= λ <=
                  checked.bracket[2] + 8 * ε(T) * largest
        end
    end
    # An equality's columns too.
    held(e) = B.to(Quadratic{T}(
        3; b = ones(T, 3), D = Diagonal(ones(R, 3)),
        lowRank = Equalities(T[1 0; 1 two(e); 0 two(e)], T[1, 0])))
    @test isequal(solve(held(-down - 3)).x, solve(held(0)).x)
end

@testset "a complex core formed again on its basis is Hermitian \
          ($(B.name), $T)" for
        B in BACKENDS, T in filter(T -> T <: Complex, B.eltypes)
    # Two multiples of each column with cores that nearly cancel: the entries
    # are formed again in twice the precision, the diagonal's among them,
    # where rounding left an imaginary part, and a plan by blocks refused it.
    R = real(T)
    rng = Xoshiro(4)
    for _ in 1:8
        groups = map(([1], [2], [3], [1, 2, 3])) do support
            u = randn(rng, T, 2length(support), 2)
            phase = cis(R(rand(rng)))
            LowRank(hcat(u, u .* phase), zeros(T, 4),
                    Diagonal(T[4, 8, -4 + 1//64, -8 + 1//64]); support)
        end
        q = B.to(Quadratic{T}(6; b = randn(rng, T, 6), blockSizes = [2, 2, 2],
                              D = Diagonal(fill(R(40), 6)),
                              lowRank = collect(groups)))
        p = Quadratics._onColumnBasis(q)
        @test all(group -> size(group.U, 2) == 2, p.lowRank[1:3])
        @test all(group -> ishermitian(Array(group.C)), p.lowRank)
        @test relativeError(solve(q).x, setprecision(BigFloat, 256) do
                                onS(heldReference(q))
                            end) <= 100 * ε(T)
    end
end

@testset "a group's core and force on its unit columns, in the extended \
          precision ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # W = R̃CR̃ᴴ, f = R̃Cβ̃ and κ = β̃ᴴCβ̃ summed over the entries that are not
    # zero (`_wideCore`), against the products of the whole matrices in
    # BigFloat: every entry within the extended precision's rounding of its
    # terms, and W Hermitian to the bit. Cores that are dense, in two
    # blocks and diagonal, on columns that the basis kept (one entry of R̃)
    # and columns folded onto them.
    rng = Xoshiro(98)
    RealT = real(T)
    X = Quadratics._extendedType(T)
    # What is the working precision's is read here, and made at it
    # (`working`): within `_extended` a BigFloat's `eps` and its arithmetic
    # are the extended precision's, as the package's callers know
    # (`_decomposedForm`).
    workingε, bits = eps(RealT), precision(BigFloat)
    working(f) = RealT <: BigFloat ? setprecision(f, BigFloat, bits) : f()
    Quadratics._extended(RealT) do
        unit = eps(real(X))
        exact(A) = setprecision(() -> big.(A), BigFloat,
                                4 * precision(BigFloat))
        for trial in 1:24
            r = rand(rng, 2:8)
            m = rand(rng, 1:r)
            C = rnd(rng, T, r, r)
            C = (C + C') / 2
            h = r ÷ 2
            trial % 3 == 0 && (C[1:h, h+1:r] .= 0; C[h+1:r, 1:h] .= 0)
            trial % 4 == 0 && (C = Matrix{T}(Diagonal(real.(diag(C)))))
            R̃ = zeros(X, m, r)
            for j in 1:r
                j <= m ? (R̃[j, j] = X(2)^rand(rng, -1:1)) :
                         (R̃[:, j] .= X.(rnd(rng, T, m)) .*
                                      (rand(rng, m) .< 0.6))
            end
            β̃ = X.(rnd(rng, T, r))
            W, f, κ = Quadratics._wideCore(R̃, β̃, C, falses(r), 0)
            Rb, Cb, βb = exact(R̃), exact(C), exact(β̃)
            terms = abs.(Rb) * abs.(Cb) * abs.(Rb)'
            along = abs.(Rb) * abs.(Cb) * abs.(βb)
            @test W == W'
            @test all(abs.(exact(W) .- Rb * Cb * Rb') .<= 300 * unit .* terms)
            @test all(abs.(exact(f) .- Rb * Cb * βb) .<= 300 * unit .* along)
            @test abs(big(κ) - real(dot(βb, Cb, βb))) <=
                  300 * unit * dot(abs.(βb), abs.(Cb), abs.(βb))
        end
        # A core that is a sum over terms with weights that change from
        # point to point (`_coreTerm`, `_summedCore`): terms on columns of
        # their own and terms that share columns, summed by weights of
        # both signs, against the products of the whole matrices with the
        # summed core in BigFloat, to the same rounding of the terms; W
        # Hermitian to the bit, and the terms as they were made, for the
        # next point. A term against itself with the opposite weight
        # leaves nothing, exactly.
        for trial in 1:(DEBUGGING ? 12 : 2)
            r = rand(rng, 3:9)
            m = rand(rng, 1:r)
            R̃ = zeros(X, m, r)
            for j in 1:r
                j <= m ? (R̃[j, j] = X(2)^rand(rng, -1:1)) :
                         (R̃[:, j] .= X.(rnd(rng, T, m)) .*
                                      (rand(rng, m) .< 0.6))
            end
            β̃ = X.(rnd(rng, T, r))
            cut = rand(rng, 1:r-1)
            columns = isodd(trial) ? [1:cut, cut+1:r] : [1:r, 1:cut, cut+1:r]
            cores = map(columns) do own
                C = rnd(rng, T, length(own), length(own))
                (C + C') / 2
            end
            weights = [rand(rng, (-1, 1)) * RealT(2)^rand(rng, -3:3)
                       for _ in columns]
            parts = [Quadratics._coreTerm(R̃[:, own], β̃[own], C,
                                          falses(length(own)))
                     for (own, C) in zip(columns, cores)]
            made = deepcopy(parts)
            W, f, κ = Quadratics._summedCore(parts, weights, 0)
            Rb, βb = exact(R̃), exact(β̃)
            Cb, sizes = zero(exact(zeros(T, r, r))), zeros(BigFloat, r, r)
            for (own, C, α) in zip(columns, cores, weights)
                Cb[own, own] .+= big(α) .* exact(C)
                sizes[own, own] .+= abs(big(α)) .* abs.(exact(C))
            end
            terms = abs.(Rb) * sizes * abs.(Rb)'
            along = abs.(Rb) * sizes * abs.(βb)
            @test W == W'
            @test all(abs.(exact(W) .- Rb * Cb * Rb') .<= 300 * unit .* terms)
            @test all(abs.(exact(f) .- Rb * Cb * βb) .<= 300 * unit .* along)
            @test abs(big(κ) - real(dot(βb, Cb, βb))) <=
                  300 * unit * dot(abs.(βb), sizes, abs.(βb))
            @test all(isequal(getfield(part, name), getfield(before, name))
                      for (part, before) in zip(parts, made)
                      for name in fieldnames(typeof(part)))
            # The core as a sum writes it, in the working precision, is
            # another matrix than the terms' sum by that sum's rounding,
            # which is beyond the extended precision's on a stiff term.
            # With the rounding as a term (`_roundingTerm`) the sum is the
            # stored core's, as `_wideCore` forms it whole; terms that are
            # not those of the stored core are refused. The stored core is
            # not written (for a BigFloat working type the extended type
            # is its own, and the term's difference was taken in it: the
            # nightly's extended tier, 2026-12-31).
            stored = working() do
                summed = zeros(T, r, r)
                for (own, C, α) in zip(columns, cores, weights)
                    summed[own, own] .+= α .* C
                end
                (summed + summed') / 2
            end
            asStored = copy(stored)
            rounding = Quadratics._roundingTerm(T, R̃, β̃, stored, cores,
                                                columns, weights, workingε)
            @test stored == asStored
            W, f, κ = Quadratics._summedCore([parts; rounding],
                                             [weights; 1], 0)
            whole = Quadratics._wideCore(R̃, β̃, stored, falses(r), 0)
            Sb = exact(stored)
            @test W == W'
            @test all(abs.(exact(W) .- Rb * Sb * Rb') .<= 300 * unit .* terms)
            @test all(abs.(exact(f) .- Rb * Sb * βb) .<= 300 * unit .* along)
            @test all(abs.(exact(W) .- exact(whole[1])) .<=
                      300 * unit .* terms)
            @test abs(big(κ) - big(whole[3])) <=
                  300 * unit * dot(abs.(βb), sizes, abs.(βb))
            stale = [2 * weights[1]; weights[2:end]]
            @test_throws ArgumentError Quadratics._roundingTerm(
                T, R̃, β̃, stored, cores, columns, stale, workingε)
        end
        part = Quadratics._coreTerm(ones(X, 1, 2), X[3, 3],
                                    Matrix{T}(Diagonal(T[5, 7])), falses(2))
        W, f, κ = Quadratics._summedCore((part, part), (1, -1), 0)
        @test iszero(W) && iszero(f) && iszero(κ)
        # Two equal columns with opposite cores leave nothing, exactly.
        # With the second core a rounding off, what is left is two
        # roundings of the working precision: an entry as it is, and zero
        # where the second column left the basis, its coefficients right
        # to a rounding of that precision.
        equal = ones(X, 1, 2)
        W, f, κ = Quadratics._wideCore(equal, X[3, 3],
                                       Matrix{T}(Diagonal(T[5, -5])),
                                       falses(2), 0)
        @test iszero(W) && iszero(f) && iszero(κ)
        off = Matrix{T}(Diagonal(T[5, -5 * (1 + 2 * workingε)]))
        kept = Quadratics._wideCore(equal, zeros(X, 2), off, falses(2),
                                    workingε)
        left = Quadratics._wideCore(equal, zeros(X, 2), off, [false, true],
                                    workingε)
        @test !iszero(first(kept)) && iszero(first(left))
    end
end

@testset "cores that cancel on equal columns leave their linear part \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # −|sᴴx|² + |sᴴx + 1|² = 2Re(sᴴx) + 1: no column is left, the linear part
    # is in b and the constant in c, exactly (to rounding in a wide type,
    # whose quotient of equal numbers is not one); beside a column of its own
    # the cancelling pair leaves, and the column stays as it is.
    left(p, b) = real(T) <: Union{Float32, Float64} ?
                 Array(p.b) == b && p.c == 1 :
                 relativeError(p.b, b) <= 10ε(T) && abs(p.c - 1) <= 10ε(T)
    rng = Xoshiro(3)
    n = 9
    s, v = whole(rng, T, n), whole(rng, T, n)
    b = whole(rng, T, n)
    q = B.to(Quadratic{T}(n; b, lowRank = LowRank(hcat(s, s), T[0, 1],
                                                  T[1 0; 0 -1])))
    p = Quadratics._onColumnBasis(q)
    @test left(p, b .+ s)
    @test iszero(Array(only(p.lowRank).U)) && iszero(Array(only(p.lowRank).C))
    q = B.to(Quadratic{T}(n; b, lowRank = LowRank(hcat(s, v, s), T[0, 3, 1],
                                                  Diagonal(T[1, 2, -1]))))
    p = Quadratics._onColumnBasis(q)
    @test left(p, b .+ s)
    scale = only(Array(only(p.lowRank).β)) / 3
    @test ispow2(real(scale)) &&
          Array(only(p.lowRank).U) == scale .* reshape(v, n, 1) &&
          Array(only(p.lowRank).C) == [2 / scale^2;;]
end

# -----------------------------------------------------------------------------
# The solves and checks on it
# -----------------------------------------------------------------------------

@testset "stiff columns that depend on each other: every solve and check \
          against the exact references ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    n = 16
    for name in DEPENDENT_COLUMNS, core in CORE_KINDS
        rng = Xoshiro(5)
        U, rank = dependentColumns(name, rng, T, n)
        q = B.to(groupQuadratic(rng, T, U, coreOf(core, rng, T, size(U, 2))))
        W = B.to(rnd(rng, T, n, 2))
        x, Y, λ = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, A \ big.(Array(W)), exactEigen(q)[1][1]
        end
        solved = solve(q)
        @test solved.status === :converged && solved.coreRank == rank
        @test relativeError(solved.x, x) <= 1e3 * ε(T)
        @test relativeError(solve(q, W).x, Y) <= 1e3 * ε(T)
        @test abs(definiteCheck(q).λ - λ) <= 1e3 * ε(T) * λ
        @test definiteCheck(q; method = InertiaCount(T)).status === :definite
        # Conjugate gradients hold the basis's stiff columns, no more than
        # there are directions. (Not on cores or remainders that leave a
        # column less stiff than what they hold.)
        (core === :spread || name === :close) && continue
        iterated = solve(q; method = iterating(T))
        @test iterated.status === :converged
        @test get(iterated.details, :stiffColumns, 0) <= rank
        @test relativeError(iterated.x, x) <= allowance(q, iterated, T)
    end
end

@testset "a soft column beside a stiff pair near each other keeps its core \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Two stiff columns at a small distance and a soft one along what
    # separates them: folded onto it, their remainder would load the soft
    # one's core with a large one, and lose it.
    n = 16
    for distance in (2^30, 2^10, 2^5), stiffness in (1e5, 1e10)
        rng = Xoshiro(6)
        s, v = whole(rng, T, n), whole(rng, T, n)
        U = hcat(s, s .+ v ./ distance, v .+ whole(rng, T, n) ./ 4)
        core = Matrix{T}(Diagonal([stiffness, stiffness, 1] ./ 2^40))
        q = B.to(groupQuadratic(rng, T, U, core))
        x = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs
        end
        @test relativeError(solve(q).x, x) <= 1e3 * ε(T)
    end
end

@testset "cores that cancel on columns near each other: what is left of them \
          to its own rounding ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # c and −c (or 1 − c) on columns a small distance apart cancel on the
    # column kept: summed in the working precision their core would be off by
    # a rounding of c, far above those of A's least eigenvalue.
    n, c = 12, 2^20
    for distance in (2^4, 2^10, 2^20, 2^30), left in (0, 1)
        rng = Xoshiro(21)
        s, v, w = whole(rng, T, n), whole(rng, T, n), whole(rng, T, n)
        q = B.to(groupQuadratic(rng, T, hcat(s, s .+ v ./ distance, w),
                                Matrix{T}(Diagonal([c, left - c, 1]))))
        p = Quadratics._onColumnBasis(q)
        # The same function to the roundings of the terms on the basis.
        @test size(only(p.lowRank).U, 2) == 3 && sameFunction(q, p, T)
        λ = exactly(() -> exactEigen(q)[1][1], T)
        checked = definiteCheck(q)
        lo, hi = checked.bracket
        @test abs(checked.λ - λ) <= 100 * ε(T) * abs(λ)
        @test lo - 10 * ε(T) * abs(lo) <= λ <= hi + 10 * ε(T) * abs(hi)
        @test checked.negativeCount == 1
    end
end

# -----------------------------------------------------------------------------
# The core where its terms cancel
# -----------------------------------------------------------------------------

# Groups whose cores lose to the working precision what their terms cancel
# to (developer notes §6, "The core where its terms cancel"), on columns of
# whole numbers over 2²⁰, of a length near one. The stiff entries are the
# largest power of two that leaves the cores' entries whole numbers of the
# type, so that the group as stored is the one meant, and what is left of
# them is light: `:opposite`, two families on the same columns whose stiff
# cores cancel; `:lowRank`, a stiff core of rank one on two columns and a
# light column in their span; `:apart`, two columns apart whose core is a
# stiff one of rank one and a light entry. With the factors that are left.
function cancellingGroup(name, rng, T, n)
    s, v = whole(rng, T, n) ./ 2^20, whole(rng, T, n) ./ 2^20
    w = T(2)^(min(precision(real(T)), 110) - 4)
    G, E = T[2 1; 1 3], T[1 0; 0 2]
    name === :opposite &&
        return hcat(s, v, s, v), T[w.*G 0 .* G; 0 .* G E.-w.*G], 2
    name === :lowRank && return hcat(s, v, s .- v), T[w w 0; w w 0; 0 0 1], 2
    name === :apart && return hcat(s, v), T[w w; w w+1], 2
    error("no group $name")
end

@testset "a core whose terms cancel is the group's, from the extended \
          precision ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    n = 12
    for name in (DEBUGGING ? (:opposite, :lowRank, :apart) : (:lowRank,))
        rng = Xoshiro(31)
        U, C, rank = cancellingGroup(name, rng, T, n)
        q = B.to(groupQuadratic(rng, T, U, C))
        W = B.to(rnd(rng, T, n, 2))
        x, Y, λ = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, A \ big.(Array(W)), exactEigen(q)[1][1]
        end
        # On its independent factors, whose core is diagonal.
        group = only(Quadratics._solvedForm(q).lowRank)
        @test size(group.U, 2) == rank && isdiag(Array(group.C))
        @test B.name == "CPU" || group.U isa B.array
        solved = solve(q)
        @test solved.status === :converged && solved.coreRank == rank
        @test relativeError(solved.x, x) <= 1e3 * ε(T)
        @test relativeError(solve(q, W).x, Y) <= 1e3 * ε(T)
        @test abs(definiteCheck(q).λ - λ) <= 1e3 * ε(T) * abs(λ)
        @test definiteCheck(q; method = InertiaCount(T)).status === :definite
    end
end

@testset "a core whose terms do not cancel stays as it is \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Columns apart under a dense core: the quadratic itself; and a column
    # that is the sum of two others under one, its offset theirs: the
    # basis's columns, with the core on them whole.
    rng = Xoshiro(32)
    n = 12
    U, _ = dependentColumns(:apart, rng, T, n)
    q = B.to(groupQuadratic(rng, T, U, coreOf(:dense, rng, T, 2)))
    @test Quadratics._solvedForm(q) === q
    U, rank = dependentColumns(:sum, rng, T, n)
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(1 .+ rand(rng, n))),
                          lowRank = LowRank(U, T[-3, 5, 2],
                                            coreOf(:dense, rng, T, 3))))
    group = only(Quadratics._solvedForm(q).lowRank)
    @test size(group.U, 2) == rank && !isdiag(Array(group.C))
end

DEBUGGING &&
@testset "a core whose terms cancel on the equalities' set \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Two columns that differ by an equality's are one on S, where their
    # stiff cores of opposite signs leave a light one, and their offsets,
    # which agree there, its own.
    n = 12
    rng = Xoshiro(33)
    f, s = whole(rng, T, n) ./ 2^20, whole(rng, T, n) ./ 2^20
    w = T(2)^(min(precision(real(T)), 110) - 4)
    group = LowRank(hcat(s, s .+ f), T[3, 5], Matrix{T}(Diagonal([w, 1 - w])))
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(1 .+ rand(rng, n))),
                          lowRank = LowRank[group, Equalities(f, T(2))]))
    W = B.to(rnd(rng, T, n, 2))
    ref, x, Y = exactly(T) do
        ref = heldReference(q)
        ref, onS(ref), fieldsOnS(ref, Array(W))
    end
    solved, fields = solve(q), solve(q, W)
    @test solved.status === fields.status === :converged
    @test relativeError(solved.x, x) <= 1e3 * ε(T)
    @test relativeError(fields.x, Y) <= 1e3 * ε(T)
    λ = minimum(ref.values)
    @test abs(definiteCheck(q).λ - λ) <= 1e3 * ε(T) * abs(λ)
end

@testset "more columns than rows ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # Any column beside a dense objective's depends on them (Max-Cut's form
    # with a product family's written side).
    rng = Xoshiro(7)
    n = 12
    V = T.(Matrix(qr(rnd(rng, T <: Complex ? ComplexF64 : Float64, n, n)).Q))
    U = hcat(V, ones(T, n), rnd(rng, T, n) ./ 100)
    C = zeros(T, n + 2, n + 2)
    C[1:n, 1:n] = Diagonal(-rand(rng, n))
    C[n+1, n+2] = C[n+2, n+1] = T(1 // 2)
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(3 .+ rand(rng, n))),
                          lowRank = LowRank(U, [zeros(T, n); T(1); T(-2)], C)))
    p = Quadratics._onColumnBasis(q)
    @test size(only(p.lowRank).U, 2) == n && sameFunction(p, q, T)
    x, λ = exactly(T) do
        A, rhs = exactSystem(q)
        A \ rhs, exactEigen(q)[1][1]
    end
    @test relativeError(solve(q).x, x) <= 1e3 * ε(T)
    @test abs(definiteCheck(q).λ - λ) <= 1e3 * ε(T) * max(abs(λ), 1)
end

@testset "dependent columns with couplings and on blocks ($(B.name), $T)" for
        B in BACKENDS, T in B.eltypes
    # The factor basis of the pointwise part, and the block path's chunks,
    # each from the groups on their bases.
    rng = Xoshiro(8)
    m = 6
    U, _ = dependentColumns(:several, rng, T, m)
    group(k) = LowRank(k .* U, T.(-sum(U; dims = 1)[1, :] ./ 2 .+ (1:5)),
                       coreOf(:even, rng, T, 5); support = [k])
    D = real(T).(4 .+ rand(rng, 4m))
    coupled = B.to(Quadratic{T}(
        2m; b = rnd(rng, T, 2m), D = Diagonal(D[1:2m]), blockSizes = [m, m],
        couplings = [PointwiseCoupling(1, 2, rnd(rng, T, m))],
        lowRank = LowRank[group(1), group(2)]))
    local_ = B.to(Quadratic{T}(
        4m; b = rnd(rng, T, 4m), D = Diagonal(D), blockSizes = fill(m, 4),
        lowRank = LowRank[group(k) for k in 1:4]))
    for q in (coupled, local_)
        x, λ = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, exactEigen(q)[1][1]
        end
        @test relativeError(solve(q).x, x) <= 1e4 * ε(T)
        checked = definiteCheck(q)
        @test abs(checked.λ - λ) <= 1e4 * ε(T) * max(abs(λ), 1)
        @test (checked.negativeCount == 0) == (λ > 0)
    end
end

@testset "dependent columns beyond the direct methods' range are folded once \
          rescaled ($(B.name), $T)" for B in BACKENDS,
        T in filter(T -> real(T) === Float64, B.eltypes)
    # Columns whose squares overflow, and a core that does on columns of unit
    # norm: the group is left as it is, whatever is asked of it, and folded
    # once the direct methods have brought it into their range by powers of
    # two. (The second's stiffness is 2^640 times the diagonal, which the
    # reference must resolve. A wide type's low words have less room, or no
    # end to it.)
    rng = Xoshiro(19)
    n = 12
    U, _ = dependentColumns(:sum, rng, T, n)
    q = groupQuadratic(rng, T, U, coreOf(:even, rng, T, 3))
    group, RealT = only(q.lowRank), real(T)
    for (u, c, d) in ((530, -1060, 0), (300, 500, 500))
        far = B.to(Quadratic{T}(
            n; b = q.b .* RealT(2)^d, D = Diagonal(q.D.diag .* RealT(2)^d),
            lowRank = LowRank(group.U .* RealT(2)^u, group.β .* RealT(2)^u,
                              group.C .* RealT(2)^c)))
        @test Quadratics._onColumnBasis(far) === far
        x = setprecision(BigFloat, 4096) do
            A, rhs = exactSystem(far)
            A \ rhs
        end
        solved = solve(far)
        @test solved.status === :converged && solved.coreRank == 2
        @test relativeError(solved.x, x) <= 1e3 * ε(T)
        @test definiteCheck(far; method = InertiaCount(T)).status === :definite
    end
end

# -----------------------------------------------------------------------------
# Beside equalities
# -----------------------------------------------------------------------------

# The columns of a group that depend on each other through the columns F of
# the equalities beside it, and how many are left on S.
function heldColumns(name, rng, T, n, F)
    s, s₂, v = whole(rng, T, n), whole(rng, T, n), whole(rng, T, n)
    name === :inSpan && return reshape(F[:, 1] .+ F[:, 2], n, 1), 0
    name === :oneInSpan && return hcat(s, F[:, 1] .- F[:, 2]), 1
    name === :pair && return hcat(s, s .+ F[:, 1]), 1
    name === :sum && return hcat(s, s₂, s .+ s₂ .- F[:, 1]), 2
    name === :near && return hcat(s, s .+ F[:, 1] .+ v ./ 2^20), 2
    name === :apart && return hcat(s, s₂), 2
    error("no columns $name")
end

@testset "stiff columns that depend on each other on the equalities' set: \
          the solves and checks against the exact ones ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    n = 14
    for name in (DEBUGGING ? (:inSpan, :oneInSpan, :pair, :sum, :near,
                              :apart) : (:pair, :near)),
        core in filter(!=(:dense), DEBUGGING ? CORE_KINDS : (:even,))

        rng = Xoshiro(9)
        F = hcat(whole(rng, T, n), whole(rng, T, n))
        U, rank = heldColumns(name, rng, T, n, F)
        φ = T.(-round.(real.(sum(F; dims = 1)[1, :]) ./ 2))
        q = B.to(groupQuadratic(rng, T, U, coreOf(core, rng, T, size(U, 2));
                                equalities = Equalities(F, φ)))
        W = B.to(rnd(rng, T, n, 2))
        ref, x, Y = exactly(T) do
            ref = heldReference(q)
            ref, onS(ref), fieldsOnS(ref, Array(W))
        end
        p = Quadratics._onColumnBasis(q)
        if name === :apart
            @test p === q
        else
            # The same function on S (not off it), on the columns left there;
            # the equalities as they are.
            @test sameFunction(p, q, T, ref; tol = 1e3)
            @test p.lowRank[2] === q.lowRank[2]
            left = Array(first(p.lowRank).U)
            @test count(!iszero, eachcol(left)) == rank
        end
        λ = minimum(ref.values)
        for method in (DirectSolve(T), iterating(T))
            # (Conjugate gradients on spread cores: to the residual's
            # resolution of the soft ones alone.)
            method isa ConjugateGradient && core === :spread && continue
            solved, fields = solve(q; method), solve(q, W; method)
            @test solved.status === fields.status === :converged
            @test relativeError(solved.x, x) <= allowance(q, solved, T)
            @test relativeError(fields.x, Y) <= allowance(q, fields, T)
        end
        @test abs(definiteCheck(q).λ - λ) <= 1e4 * ε(T) * max(λ, 1)
        @test definiteCheck(q; method = InertiaCount(T)).status === :definite
    end
end

@testset "which equalities a group's columns are folded onto \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Those on blocks of its own support. One elsewhere, or on more blocks
    # than the group's, is not beside it.
    rng = Xoshiro(10)
    m = 5
    s, F = whole(rng, T, 2m), whole(rng, T, 2m)
    top(u) = [u[1:m]; zeros(T, m)]
    equality(support) =
        Equalities(reshape(support == [1, 2] ? F : F[1:m], :, 1), T[-1];
                   support)
    group = LowRank(hcat(s, s .+ top(F)), T[1, 2], Matrix{T}(I, 2, 2);
                    support = [1, 2])
    onFirst = LowRank(hcat(s[1:m], s[1:m] .+ F[1:m]), T[1, 2],
                      Matrix{T}(I, 2, 2); support = [1])
    held(group, support) = B.to(Quadratic{T}(
        2m; D = ones(real(T), 2m), blockSizes = [m, m],
        lowRank = LowRank[group, equality(support)]))
    beside(q) = Quadratics._equalitiesBeside(q)[1]
    @test beside(held(group, [1])) == [2]
    @test beside(held(group, [1, 2])) == [2]
    @test beside(held(onFirst, [1])) == [2]
    @test isempty(beside(held(onFirst, [2])))
    @test isempty(beside(held(onFirst, [1, 2])))
    for q in (held(group, [1]), held(onFirst, [1]))
        p = Quadratics._onColumnBasis(q)
        @test size(p.lowRank[1].U, 2) == 1
        @test p.lowRank[1].support == q.lowRank[1].support
        ref, x = exactly(T) do
            ref = heldReference(q)
            ref, onS(ref)
        end
        @test sameFunction(p, q, T, ref)
        @test relativeError(solve(q).x, x) <= 1e3 * ε(T)
    end
end

@testset "mixed layouts: a group on its basis in its own field and merged \
          ($(B.name), $T)" for B in BACKENDS, T in mixedTypes(B)
    # A real block of four and a complex one of five, with a real and a
    # complex group and equalities of both fields. Every quadratic is
    # compared with its realification's exact reference. The complex group
    # goes to its basis in its own field where only that field's columns
    # share its block, and keeps the form of a realified one there; otherwise
    # with the real ones.
    S = Complex{T}
    sizes, kinds = [4, 5], [:real, :complex]
    rows = 4 + 2 * 5
    offsets(U, S) = S.([-sum(U[:, j]) / 2 + j for j in axes(U, 2)])
    cases = DEBUGGING ? Iterators.product((:none, :complex, :real, :both),
                                          (true, false)) :
                        ((:both, true), (:complex, false))
    for (equalities, merged) in cases, name in (:sum, :cancel)
        rng = Xoshiro(11)
        z, z₂, f = (whole(rng, S, 5) for _ in 1:3)
        r, r₂ = whole(rng, T, 4), whole(rng, T, 4)
        u, g = whole(rng, T, 10), whole(rng, T, 10)
        beside = equalities in (:complex, :both)
        third = beside ? z .+ z₂ .+ f : z .+ z₂
        UC = name === :sum ? hcat(z, z₂, third) : hcat(z, beside ? z .+ f : z)
        CC = Matrix{S}(name === :sum ? Diagonal([1, 2, 3]) : Diagonal([1, -1]))
        groups = LowRank[
            LowRank(UC, offsets(UC, S), CC; support = [2]),
            LowRank(hcat(r, r₂, r .- r₂), offsets(hcat(r, r₂, r .- r₂), T),
                    Matrix{T}(I, 3, 3); support = [1])]
        # A real group on the complex block's coordinates (Re, Im).
        merged && push!(groups, LowRank(
            hcat(u, equalities === :none ? 2 .* u : u .+ g),
            offsets(hcat(u, u), T), Matrix{T}(I, 2, 2); support = [2]))
        beside && push!(groups, Equalities(f, S(-3); support = [2]))
        equalities in (:real, :both) &&
            push!(groups, Equalities(g, T(-5); support = [2]))
        q = B.to(Quadratic{T}(rows; b = rnd(rng, T, rows),
                              D = fill(T(2), rows), lowRank = groups,
                              blockSizes = sizes, fields = kinds))
        whole_ = Quadratics._realification(q)
        W = B.to(rnd(rng, T, rows, 2))
        ref, x, Y = exactly(T) do
            ref = heldReference(whole_)
            ref, onS(ref), fieldsOnS(ref, Array(W))
        end
        solvedForm = Quadratics._solvedForm(q)
        @test sameFunction(solvedForm, whole_, T, ref; tol = 1e3)
        if !merged && equalities in (:none, :complex)
            @test any(group -> group.support == [2] && !group.hard &&
                               Quadratics._isRealifiedGroup(group),
                      solvedForm.lowRank)
        end
        for method in (DirectSolve(T), iterating(T))
            solved, fields = solve(q; method), solve(q, W; method)
            @test relativeError(solved.x, x) <= allowance(whole_, solved, T)
            @test relativeError(fields.x, Y) <= allowance(whole_, fields, T)
        end
        λ = minimum(ref.values)
        @test abs(definiteCheck(q).λ - λ) <= 1e4 * ε(T) * max(abs(λ), 1)
    end
end

@testset "mixed layouts: columns of the two fields that pull against each \
          other are on one basis ($(B.name), $T)" for
        B in BACKENDS, T in mixedTypes(B)
    # A complex group of two columns near each other, whose difference is
    # along v, and the real part of vᴴx again, as a real group's column or as
    # an equality's, with an offset that disagrees by one. Brought to a basis
    # in the complex field first, the pair has its difference rounded there,
    # and what the two large and opposite terms leave of that rounding was
    # the solution's error, which the terms on the last basis do not show.
    S = Complex{T}
    rng = Xoshiro(1)
    z, v = whole(rng, S, 5), whole(rng, S, 5)
    pair = hcat(z, z .+ v ./ 16)
    column = reduce(vcat, [[real(w), imag(w)] for w in v])
    # (At x = 1/2 the pair's arguments vanish.)
    offset(u) = -conj(sum(u)) / 2
    β = real(offset(v)) + 1
    for other in (LowRank(column, β, 2^10; support = [2]),
                  Equalities(column, β; support = [2]))
        q = B.to(Quadratic{T}(
            14; b = rnd(rng, T, 14), D = fill(T(2), 14), blockSizes = [4, 5],
            fields = [:real, :complex],
            lowRank = LowRank[LowRank(pair, offset.(eachcol(pair)),
                                      Matrix{S}(2^10 * I, 2, 2);
                                      support = [2]), other]))
        x = exactly(T) do
            onS(heldReference(Quadratics._realification(q)))
        end
        # (The columns held in the wide types too.)
        for method in (DirectSolve(T),
                       iterating(T; stiffness = inv(sqrt(eps()))))
            solved = solve(q; method)
            @test solved.status === :converged
            @test relativeError(solved.x, x) <= 100 * ε(T)
        end
    end
end

# -----------------------------------------------------------------------------
# Columns of different groups
# -----------------------------------------------------------------------------

# Groups on blocks of seven whose columns depend on each other across them,
# with offsets that no point meets all at once, and how many of the columns
# are apart: a column on each of two blocks and their sum on both; the same
# but for a small part; one on two blocks and its opposite on three; the same
# with one offset and the cores' sum 2⁻¹² of each; a sum beside one part, the
# other held as an equality. The cores, of order one, times `weight`.
function acrossGroups(name, rng, T, weight = 1)
    s₁, s₂, v = whole(rng, T, 7), whole(rng, T, 7), whole(rng, T, 7)
    both, off = [s₁; s₂], zeros(T, 7)
    column(u, shift, core, support) =
        LowRank(u, -sum(u) / 2 + T(shift), core * weight; support)
    first_ = column(s₁, 1, 1, [1])
    name === :parts &&
        return LowRank[first_, column(s₂, -2, 3, [2]),
                       column(both, 5, 2, [1, 2])], 2
    name === :near &&
        return LowRank[first_, column(s₂, -2, 3, [2]),
                       column([s₁ .+ v ./ 2^20; s₂], 5, 2, [1, 2])], 3
    name === :cancel &&
        return LowRank[column(both, 1, 1, [1, 2]),
                       column([both; off], 5, -1, [1, 2, 3])], 1
    name === :opposed &&
        return LowRank[column(both, 1, 1, [1, 2]),
                       column([both; off], 1, -1 + 2.0^-12, [1, 2, 3])], 1
    name === :equality &&
        return LowRank[first_, column(both, 5, 2, [1, 2]),
                       Equalities(s₂, -sum(s₂) / 2; support = [2])], 1
    error("no groups $name")
end

# Those groups beside a diagonal on three blocks of seven, right-hand sides
# W, as many as `fields`, the exact solution, fields and eigenvalues, and the
# number of columns apart.
function acrossQuadratic(name, rng, T, to; weight = 1, fields = 2)
    n = 21
    groups, rank = acrossGroups(name, rng, T, weight)
    q = to(Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(real(T).(1 .+ rand(rng, n))),
                        blockSizes = [7, 7, 7], lowRank = groups))
    W = to(rnd(rng, T, n, fields))
    x, Y, values = exactly(T) do
        ref = heldReference(q)
        onS(ref), fieldsOnS(ref, Array(W)), ref.values
    end
    return (; q, W, x, Y, values, rank)
end

@testset "conjugate gradients: stiff columns of different groups that \
          depend on each other ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # The basis is of each group's columns, and conjugate gradients hold the
    # stiff columns of all of them, on a basis of theirs (`_stiffColumns`).
    # As they were given none was held, and x was wrong by 80%, :converged.
    for name in (DEBUGGING ? (:parts, :near, :cancel, :equality) :
                             (:parts, :cancel))
        rng = Xoshiro(21)
        (; q, W, x, Y, rank) = acrossQuadratic(name, rng, T, B.to)
        # (Held in the wide types too, whose own stiffness is higher.)
        method = iterating(T; stiffness = inv(sqrt(eps())))
        # With a wall's span named, whose part is read beside them.
        for wall in (nothing, B.to(rnd(rng, T, q.n, 1)))
            solved = solve(q; method, wall)
            fields = solve(q, W; method, wall)
            @test solved.status === fields.status === :converged
            @test solved.details.stiffColumns ==
                  fields.details.stiffColumns == rank
            @test relativeError(solved.x, x) <= 1e4 * ε(T)
            @test relativeError(fields.x, Y) <= 1e4 * ε(T)
        end
    end
end

@testset "a border whose column lies along a chunk's, their cores of \
          opposite signs: the whole's counts ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # What the cores leave of the column that they share decides the border's
    # count, and it is formed with the chunk's solve for the column, which has
    # lost it at first. (By that count, certified, there was a negative
    # eigenvalue, and λ_min was −10⁴ for 1.)
    for seed in 1:(DEBUGGING ? 4 : 2)
        (; q, values) = acrossQuadratic(:cancel, Xoshiro(seed), T, B.to)
        plan = blockPlan(q; path = :blocks)
        @test length(plan.border) == 1
        solved, check = solve(q; plan), definiteCheck(q; plan)
        counts = definiteCheck(q; plan, method = InertiaCount(T))
        @test solved.status === check.status === :converged
        @test counts.status === :definite
        @test solved.negativeCount == check.negativeCount ==
              counts.negativeCount == 0
        @test abs(check.λ - minimum(values)) <= 0.02
    end
end

@testset "an ordinary border's counts are certain near λ_min \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Chunks with columns of their own and a group across them: eight of a
    # few, or three of more than a bordered matrix is formed again for. In the
    # working precision the counts nearest to λ_min are open, and beside an
    # open one a search bisects both sides to full resolution: 41 counts a
    # check where 12 close the bracket. Taken again in the extended type they
    # are certain.
    sizes = [(8, 40, 4, 1:(DEBUGGING ? 6 : 3))]
    T <: LinearAlgebra.BlasFloat &&
        push!(sizes, (3, 215, Quadratics._REFORMED_ORDER + 5, 1:1))
    for (blocks, m, columns, seeds) in sizes
        steps, n = 0, blocks * m
        for seed in seeds
            rng = Xoshiro(seed)
            across(m, k; options...) = LowRank(
                rnd(rng, T, m, k) ./ T(sqrt(m)), zeros(T, k),
                (A = rnd(rng, T, k, k) ./ T(sqrt(k / 4));
                 Matrix(Hermitian(A * A' + I))); options...)
            q = B.to(Quadratic{T}(
                n; D = Diagonal(real(T).(1 .+ rand(rng, n))),
                blockSizes = fill(m, blocks),
                lowRank = LowRank[[across(m, columns; support = [k])
                                   for k in 1:blocks]; across(n, 2)]))
            plan = blockPlan(q; path = :blocks)
            @test length(plan.border) == 1
            check = definiteCheck(q; plan)
            whole = definiteCheck(q; plan = blockPlan(q; path = :whole))
            @test check.status === whole.status === :converged
            # (The whole's bracket is wide beside the many columns.)
            width(result) = result.bracket[2] - result.bracket[1]
            @test abs(check.λ - whole.λ) <= 16 * ε(T) + width(whole)
            @test width(check) <= 100 * ε(T)
            steps += check.iterations
        end
        @test steps <= 20 * length(seeds)
    end
end

@testset "a border along the stiff columns of many chunks: its counts are \
          certified without the whole's ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # A stiff column on each of more blocks than the whole's bordered matrix
    # is formed again for, and one group across them whose column is made of
    # theirs, its core of their sign or of the opposite one. In the working
    # precision the counts near λ_min are open: with nothing after them but
    # the whole's, the bracket was 6e-3 wide.
    rng, R = Xoshiro(23), real(T)
    G, m = Quadratics._REFORMED_ORDER + 5, 3
    stiff = R(2)^round(Int, -3 / 4 * log2(ε(T)))
    columns = [rnd(rng, T, m) for _ in 1:G]
    diagonals = [R.(1 .+ rand(rng, m)) for _ in 1:G]
    # A's eigenvalues below λ, by Haynsworth's formula.
    function below(λ, core)
        weights = [sum(abs2.(big.(u)) ./ (big.(d) .- λ))
                   for (u, d) in zip(columns, diagonals)]
        chunks = [1 / big(stiff) + w for w in weights]
        border = 1 / big(core) + sum(weights ./ (big(stiff) .* chunks))
        return sum(d -> count(<(λ), d), diagonals) - count(<(0), chunks) +
               (border > 0) - (core > 0)
    end
    for core in (stiff, -stiff / 2G)
        λ = exactly(T) do
            lo, hi = big(0.0), big(3.0)
            for _ in 1:precision(BigFloat)
                middle = (lo + hi) / 2
                below(middle, core) == 0 ? (lo = middle) : (hi = middle)
            end
            hi
        end
        q = B.to(Quadratic{T}(
            G * m; D = Diagonal(reduce(vcat, diagonals)),
            blockSizes = fill(m, G),
            lowRank = LowRank[[LowRank(columns[k], zero(T), stiff;
                                       support = [k]) for k in 1:G];
                              LowRank(reduce(vcat, columns), zero(T), core)]))
        plan = blockPlan(q; path = :blocks)
        @test length(plan.chunks) == G && length(plan.border) == 1
        check = definiteCheck(q; plan)
        lo, hi = check.bracket
        @test check.status === :converged && check.negativeCount == 0
        @test lo <= λ <= hi && hi - lo <= 100 * ε(T)
        @test definiteCheck(q; plan,
                            method = InertiaCount(T)).status === :definite
    end
end

# Pairs of blocks of four, their stiff cores of ε to `power`, by `name`:
#   - `:near`, `:opposed`: a stiff column on each first block and another
#     across the pair, nearly the same, or the same with a core that all but
#     cancels the first one's, and a column of a negative core on all blocks;
#   - `:aside`: as `:opposed`, with two columns of negative cores on the
#     blocks, u + r and u − r on each stiff column u for an r orthogonal to
#     it, whose entries no product with u holds exactly;
#   - `:across`: a column of core one on each block, and across all of them
#     and all but the last two stiff columns nearly the same whose cores all
#     but cancel.
# The diagonal puts λ_min at `least`. The quadratic and its λ_min.
function pairedQuadratic(name, rng, T, least, power = -1 / 2)
    RealT, pairs, s = real(T), 4, 4
    n = 2 * pairs * s
    stiff, near = (RealT(2)^round(Int, p * log2(ε(T)))
                   for p in (power, 1 / 4))
    d = RealT.(1 .+ rand(rng, n))
    groups, negative = LowRank[], [LowRank(rnd(rng, T, n) ./ 2, zero(T), -1)]
    if name === :across
        u, v = whole(rng, T, n - s) ./ 2^20, whole(rng, T, n) ./ 2^20
        append!(groups, LowRank(rnd(rng, T, s), zero(T), 1; support = [k])
                for k in 1:2*pairs)
        negative = [LowRank([u; zeros(T, s)] .+ v ./ stiff, zero(T), stiff),
                    LowRank(u, zero(T), 1 - stiff;
                            support = collect(1:2*pairs-1))]
    elseif name === :aside
        d .= 1
        negative = [zeros(T, n), zeros(T, n - s)]
    end
    for j in 1:(name === :across ? 0 : pairs)
        u, v = whole(rng, T, s) ./ 2^20, whole(rng, T, s) ./ 2^20
        column, core = name === :near ? (u .+ near .* v, 2 * stiff) :
                                        (u, 1 - stiff)
        push!(groups, LowRank(u, zero(T), stiff; support = [2j - 1]),
              LowRank([column; zero(u)], zero(T), core;
                      support = [2j - 1, 2j]))
        name === :aside || continue
        r = conj.([u[2], -u[1], u[4], -u[3]])
        rows = 2 * (j - 1) * s .+ (1:s)
        negative[1][rows], negative[2][rows] = u .+ r, u .- r
    end
    name === :aside && (negative = [
        LowRank(negative[1], zero(T), -1),
        LowRank(negative[2], zero(T), -1; support = collect(1:2*pairs-1))])
    append!(groups, negative)
    b = rnd(rng, T, n)
    at(d) = Quadratic{T}(n; b, D = Diagonal(RealT.(d)),
                         blockSizes = fill(s, 2 * pairs), lowRank = groups)
    lowest(q) = minimum(heldReference(q).values)
    return exactly(T) do
        q = at(d .+ (least - lowest(at(d))))
        q, lowest(q)
    end
end

@testset "a border across chunks whose own columns nearly agree, or whose \
          cores cancel, or its own: its counts hold what is lost there \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # λ_min a little above zero or below it. The forces that a chunk's solve
    # puts on such columns are large and cancel, and its small system leaves
    # a rounding of them, which moves the border's count with the sum of their
    # squares. Estimated by the chunk's coordinates alone it was left out:
    # the counts were certified on the wrong side of λ_min, and the bracket
    # missed it. Where the border's own cores cancel (`:across`), its matrix
    # in the working precision has nothing left of their sum, and an estimate
    # weighed against that did the same; and where a border column is the
    # stiff one and more (`:aside`), what the products on the coordinates
    # round off does not cancel as the forces do.
    for (name, power) in ((:near, -1 / 2), (:opposed, -1 / 2),
                          (:across, -1 / 2), (:aside, -2 / 5)),
        side in (1, -1), seed in 1:(DEBUGGING ? 4 : 2)

        q, λ = pairedQuadratic(name, Xoshiro(seed), T, side * ε(T)^(5 / 8),
                               power)
        q = B.to(q)
        plan = blockPlan(q; path = :blocks)
        @test 1 <= length(plan.border) <= 2 && length(plan.chunks) > 1
        check = definiteCheck(q; plan)
        lo, hi = check.bracket
        @test check.status === :converged
        @test lo - 100 * ε(T) <= λ <= hi + 100 * ε(T)
        counts = definiteCheck(q; plan, method = InertiaCount(
            T; singularTolerance = 0))
        @test counts.status === (side > 0 ? :definite : :notConcave)
        @test solve(q; plan).negativeCount == (side < 0)
    end
end

@testset "a program's own matrix counted in twice the precision beside such a \
          border ($T)" for T in (Float64, ComplexF64)
    # At a stiffness that leaves Float64 nothing of λ_min, as a caller asks
    # whether what it assembled in Float64 is inside: the counts in Twice64
    # said that it was with λ_min below zero, too.
    for name in (:near, :opposed), side in (1, -1),
        seed in 1:(DEBUGGING ? 4 : 2)

        q, λ = pairedQuadratic(name, Xoshiro(seed), T, side * 1e-10, -3 / 4)
        own = Quadratic{T <: Complex ? Complex{Twice64} : Twice64}(q)
        plan = blockPlan(own; path = :blocks)
        reaches(above) = definiteCheck(own; plan, method = InertiaCount(
            Twice64; above)).status === :definite
        @test reaches(max(λ, 0) / 2) == (side > 0)
        @test !reaches(2 * abs(λ))
    end
end

@testset "a chunk with a soft direction that the working precision loses: \
          the whole's counts ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # A heavy group that leaves three rows one soft direction, and two cores
    # whose sum is one on a column with a part along it. The chunk's solve
    # for the border's column loses that sum, and the direction with it: its
    # solution, its residual and a second solve are as small as if there were
    # nothing there. By an estimate from them the counts certified λ_min =
    # 0.9997 for −17.3.
    stiff = real(T)(2)^round(Int, -3 / 4 * log2(ε(T)))
    for (H, u, z) in (([2 0; -2 1; 0 1], [2, 1], [-2, -2, 0, 0]),
                      ([2 0; -1 -2; -2 -1], [1, 2], [1, 0, 1, 0]))
        q = Quadratic{T}(
            4; b = ones(T, 4), D = Diagonal(ones(real(T), 4)),
            blockSizes = [2, 1, 1],
            lowRank = [LowRank(T.(H), zeros(T, 2), Diagonal(fill(stiff, 2));
                               support = [1, 2]),
                       LowRank(T.(u), zero(T), stiff; support = [1]),
                       LowRank(T.([u; 0]), zero(T), 1 - stiff;
                               support = [1, 2]),
                       LowRank(T.(z), zero(T), -4)])
        λ, x = exactly(T) do
            reference = heldReference(q)
            minimum(reference.values), onS(reference)
        end
        q = B.to(q)
        for path in (:blocks, :whole)
            plan = blockPlan(q; path)
            check, solved = definiteCheck(q; plan), solve(q; plan)
            counts = definiteCheck(q; plan, method = InertiaCount(T))
            @test check.status === :converged && check.negativeCount == 1
            @test abs(check.λ - λ) <= 4 * ε(T) * stiff
            @test counts.status === solved.status === :notConcave
            @test solved.negativeCount == 1
            @test relativeError(solved.x, x) <= 10 * ε(T)
        end
    end
end

# -----------------------------------------------------------------------------
# Solutions refined in twice the working precision
# -----------------------------------------------------------------------------

@testset "a direct solve whose terms cancel between groups is refined to \
          the working precision ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # By both paths, and with a wall's span named. Without the refinement the
    # solutions are off by 10⁵ to 10¹⁵ roundings and say `:converged`, with a
    # residual at the rounding. Cores of opposite signs lose their sum in the
    # bordered system in Float64, and where their offsets agree (`:opposed`)
    # the terms do not show it.
    for name in (DEBUGGING ?
                 (:parts, :near, :cancel, :opposed, :equality) :
                 (:parts, :opposed))
        rng = Xoshiro(22)
        (; q, W, x, Y) = acrossQuadratic(name, rng, T, B.to)
        for path in (:whole, :blocks),
            wall in (nothing, B.to(rnd(rng, T, 21, 1)))

            plan = blockPlan(q; path)
            solved, fields = solve(q; plan, wall), solve(q, W; plan, wall)
            @test relativeError(solved.x, x) <= 100 * ε(T)
            @test relativeError(fields.x, Y) <= 100 * ε(T)
            # (Rounded back from the extended type.)
            real(T) === BigFloat &&
                @test all(v -> precision(real(v)) == precision(imag(v)) ==
                               precision(BigFloat), solved.x)
            for result in (solved, fields)
                # (With the wall's span named, beside nearly equal columns,
                # the counts may be open, and with them the status.)
                @test result.negativeCount == 0 || name === :near &&
                      wall !== nothing && result.negativeCount === nothing
                wall === nothing && @test result.status === :converged
                # (The fields have no offsets, whose terms may be the ones
                # that cancel.)
                result === fields && isempty(result.details) && continue
                # (The whole's small system may have lost the sum of the
                # opposite cores, and be singular with it, as LAPACK's
                # factorization finds it: the extended type then solves the
                # whole.)
                (; rounds, outcome) = result.details.refinement
                lost = path === :whole && name in (:cancel, :opposed)
                @test outcome === :settled || lost && outcome === :extended
                @test outcome === :extended ||
                      1 <= rounds <= result.iterations
            end
            name === :opposed ||
                @test solved.details.refinement.cancellation > 1e4
            plain = solve(q; plan, wall,
                          method = DirectSolve(T; refinementSteps = 0))
            @test isempty(plain.details) && plain.iterations == 0
            @test plain.status === :singular ||
                  relativeError(plain.x, x) > 1e4 * ε(T)
        end
    end
end

@testset "fields refined together come out as each does alone \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Beside nearly equal columns some settle in the rounds that all are
    # taken through at once (`_refinedTogether`), and others go on alone.
    for name in (:parts, :near, :cancel), path in (:whole, :blocks)
        (; q, W, Y) = acrossQuadratic(name, Xoshiro(33), T, B.to; fields = 9)
        plan = blockPlan(q; path)
        together = solve(q, W; plan)
        @test together.status === :converged
        # (Fields have no offsets, whose terms may be the ones that cancel.)
        refinement = get(together.details, :refinement, nothing)
        @test refinement === nothing ? name !== :near :
              refinement.outcome in (:settled, :extended)
        for k in axes(W, 2)
            alone = solve(q, W[:, k:k]; plan)
            @test relativeError(together.x[:, k:k], Y[:, k:k]) <= 100 * ε(T)
            @test relativeError(alone.x, Y[:, k:k]) <= 100 * ε(T)
        end
    end
end

# Two chunks of three blocks, on each two columns nearly the same whose cores
# all but cancel, and across them a group whose cores are heavier by orders.
function heavyAcross(rng, T)
    stiff, heavy = (real(T)(2)^round(Int, p * log2(ε(T)))
                    for p in (-1 / 2, -7 / 8))
    groups = LowRank[]
    for blocks in (1:3, 4:6)
        u, v = rnd(rng, T, 6), rnd(rng, T, 9)
        push!(groups, LowRank(u, zero(T), stiff; support = blocks[1:2]),
              LowRank([u; zeros(T, 3)] .+ v ./ stiff, zero(T), 1 - stiff;
                      support = blocks))
    end
    push!(groups, LowRank(rnd(rng, T, 18, 3), zeros(T, 3),
                          heavy .* coreOf(:dense, rng, T, 3)))
    return Quadratic{T}(18; b = rnd(rng, T, 18),
                        D = Diagonal(real(T).(1 .+ rand(rng, 18))),
                        blockSizes = fill(3, 6), lowRank = groups)
end

@testset "a solution has settled only where errors measured there are small \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Nearly equal columns by blocks, a wall's span named, whose solves miss a
    # part of the errors now and then: steps below the rounding beside errors
    # that had halved passed for settled, and with these draws left x or the
    # fields off by 10⁻¹³ to 10⁻⁶ in Float64, `:converged` and `:settled`.
    for seed in (DEBUGGING ? (14, 17, 89, 92, 119, 171, 229, 253, 294) :
                             (14, 92, 229))
        rng = Xoshiro(seed)
        (; q, W, x, Y) = acrossQuadratic(:near, rng, T, B.to)
        plan, wall = blockPlan(q; path = :blocks), B.to(rnd(rng, T, 21, 1))
        solved, fields = solve(q; plan, wall), solve(q, W; plan, wall)
        for (result, reference) in ((solved, x), (fields, Y))
            @test relativeError(result.x, reference) <= 100 * ε(T)
            @test result.details.refinement.outcome in (:settled, :extended)
        end
    end
    # Cores that cancel beside a small λ_min: a round's solve leaves √ε of
    # the error it corrects or more, along the least direction, and the first
    # one's step alone passed for all of it, off by up to 3 × 10⁻⁸. Beside a
    # heavy group across the chunks the first solution is far off, so that
    # the second step was small beside the first and passed for the last,
    # where the rounds after it leave a twentieth of the error or more each:
    # off by up to 3 × 10⁻⁹.
    for name in (:small, :heavy), seed in 1:(DEBUGGING ? 8 : 2)
        rng = Xoshiro(seed)
        q = name === :small ?
            pairedQuadratic(:opposed, rng, T, sqrt(ε(T)), -1 / 4)[1] :
            heavyAcross(rng, T)
        W = rnd(rng, T, q.n, 2)
        x, Y = exactly(T) do
            reference = heldReference(q)
            onS(reference), fieldsOnS(reference, W)
        end
        q, W = B.to(q), B.to(W)
        for path in (:whole, :blocks)
            plan = blockPlan(q; path)
            for (result, reference) in ((solve(q; plan), x),
                                        (solve(q, W; plan), Y))
                @test relativeError(result.x, reference) <= 4 * ε(T)
                @test result.details.refinement.outcome in
                      (:settled, :extended)
            end
        end
    end
end

@testset "what a settled solution promises beside a soft direction \
          ($(B.name), $T)" for
        B in BACKENDS, T in filter(T -> real(T) === Float64, B.eltypes)
    # I + wuuᴴ on two rows and (1 − w)vvᴴ on three, v = (u, g/w): no solve in
    # the working precision holds the sum of the cores, and the last diagonal
    # entry leaves the least eigenvalue λ. The errors say that a solution is
    # right to ε/(4λ), and the steps have to count what the polishes move:
    # without it a fifth of these were off by more than 16ε, and a twentieth
    # are with it.
    off = settled = 0
    for u in ([1, 1], [1, 2], [2, -1], [1, 3]), g in 1:(DEBUGGING ? 3 : 1),
        w in 2.0 .^ (10:(DEBUGGING ? 3 : 9):46), λ in (1e-3, 1e-4)

        λ̂, tail, s = big(λ), g / w, sum(abs2, u)
        c = (1 - big(w)) * big(tail)
        last_ = λ̂ - c * big(tail) + c^2 * s / (1 - λ̂ + s)
        U, V = reshape(T.(u), 2, 1), reshape(T[u; tail], 3, 1)
        for b in (T[1, 1, 1], T[0, 0, 1], T[1, 2, 3])
            q = B.to(Quadratic{T}(
                3; b, D = Diagonal([1.0, 1.0, Float64(last_)]),
                blockSizes = [2, 1],
                lowRank = LowRank[
                    LowRank(U, zeros(T, 1), fill(T(w), 1, 1); support = [1]),
                    LowRank(V, zeros(T, 1), fill(T(1 - w), 1, 1);
                            support = [1, 2])]))
            solved = solve(q; plan = blockPlan(q; path = :whole))
            # (The softest cores beside λ = 10⁻³ are not refined.)
            isempty(solved.details) && continue
            solved.details.refinement.outcome === :settled || continue
            A, rhs = exactSystem(q)
            wrong = relativeError(solved.x, A \ rhs)
            @test wrong <= (16 + 1 / (2λ)) * ε(T)
            settled += 1
            off += wrong > 16 * ε(T)
        end
    end
    @test 10 * off <= settled > 0
end

@testset "a large quadratic's solution settles beside many stiff columns \
          ($(B.name), $T)" for
        B in BACKENDS, T in filter(T -> real(T) === Float64, B.eltypes)
    # Columns that are apart, of two groups, too many of them for a solve in
    # the extended type, at a stiffness where a solve in one pass leaves more
    # along them than the error it corrects, and more directions than a
    # polish takes: such solutions stayed as they came, `:unsettled`. (x is
    # exact: whole, with every column's argument zero.)
    rng = Xoshiro(29)
    m, p = 90, 90
    n = 3m
    x = round.(whole(rng, T, n) ./ 2^12)
    group(rows, support, core) = begin
        U = reshape(whole(rng, T, length(rows) * p), :, p) ./ 2^20
        LowRank(U, -(U' * x[rows]), Matrix{T}(core * I, p, p); support)
    end
    D = 1 .+ rand(rng, 0:63, n) ./ 64
    for core in (2.0^42, 2.0^46)
        q = B.to(Quadratic{T}(
            n; b = D .* x, D = Diagonal(D), blockSizes = [m, m, m],
            lowRank = LowRank[group(1:2m, [1, 2], core),
                              group(1:n, [1, 2, 3], core)]))
        solved = solve(q)
        @test solved.status === :converged
        @test solved.details.refinement.outcome === :settled
        @test relativeError(solved.x, x) <= ε(T)
    end
end

@testset "the wall's span beside columns that depend on each other \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # λ_min at ε^(3/4) of the diagonal (above the singular window), on S with
    # an equality, in a group whose third column is the sum of two others and
    # whose last two are one column with opposite cores and offsets of their
    # own, which leaves a linear part. The solution lies along the wall, and
    # is what the span's part makes it: formed from the group on its basis,
    # right to ε, that was off by up to 10⁻⁴ in Float64, `:converged`.
    n, above = 9, max(ε(T)^(3 / 4), 1000 * ε(T))
    for held in (false, true), seed in 1:(DEBUGGING ? 3 : 1)
        rng = Xoshiro(seed)
        s, s₂, s₃, f = (whole(rng, T, n) ./ 2^20 for _ in 1:4)
        groups = LowRank[LowRank(hcat(s, s₂, s .+ s₂, s₃, s₃),
                                 rnd(rng, T, 5),
                                 Matrix{T}(Diagonal(T[4, 3, -5, 2, -2])))]
        held && push!(groups, Equalities(f, rnd(rng, T, 1)[1]))
        b = rnd(rng, T, n)
        at(d) = Quadratic{T}(n; b, D = fill(real(T)(d), n), lowRank = groups)
        q, x, w = exactly(T) do
            least = minimum(heldReference(at(1)).values) - 1
            q = at(-least * (1 + above))
            ref = heldReference(q)
            q, onS(ref), ref.vectors[:, argmin(ref.values)]
        end
        lowest, v = T.(w), rnd(rng, T, n)
        v .-= lowest .* dot(lowest, v)
        wall = B.to(reshape(lowest .+ v ./ (1000 * norm(v)), n, 1))
        for method in (DirectSolve(T), iterating(T))
            solved = solve(B.to(q); method, wall)
            @test solved.status === :converged
            @test relativeError(solved.x, x) <= 1e4 * ε(T)
        end
    end
end

@testset "a right-hand side along stiff columns, solved a second time \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # Columns 1/√ε of the diagonal and a right-hand side r = Aδ, which lies
    # along them: the terms D⁻¹r and D⁻¹U₊η of its solution cancel to √ε of
    # themselves, and the rounding of η leaves the solution an error along
    # the columns, whose residual is √ε of r. Solved a second time with the
    # forces η taken off r (`_borderedSolve!`) it leaves a residual of a few
    # roundings of r: through the whole quadratic, chunks with columns of
    # their own, a border over every block, and the block of a rule.
    rng, R = Xoshiro(77), real(T)
    function stiff(rows, support = nothing)
        U = reshape(whole(rng, T, 2rows), rows, 2)
        weight = R(2)^round(Int, -log2(sqrt(ε(T)) * sum(abs2, U)))
        return LowRank(U, zeros(T, 2), Matrix{T}(Diagonal(weight .* [1, 2]));
                       support)
    end
    blocks(groups) = Quadratic{T}(18; D = Diagonal(R.(1 .+ rand(rng, 18))),
                                  blockSizes = fill(3, 6), lowRank = groups)
    apart = [stiff(6, [1, 2]), stiff(6, [3, 4]), stiff(6, [5, 6])]
    chunked, bordered = blocks(apart), blocks([apart; stiff(18)])
    plan(q, path = :blocks) = blockPlan(q; path)
    @test length(plan(chunked).chunks) == 3 && isempty(plan(chunked).border)
    @test plan(bordered).border == [4]
    ruled = [ruleQuadratic(rng, T; kind, extra = sizes -> [stiff(sum(sizes))])
             for kind in (DEBUGGING ? (:operator, :ports) : ())]
    for (q, path) in Any[(chunked, :blocks), (bordered, :blocks),
                         (bordered, :whole), ((q, :whole) for q in ruled)...]
        A = exactSystem(q)[1]
        r = T.(A * big.(rnd(rng, T, q.n, 2)))
        moved = B.to(q)
        setup = Quadratics._directSetup(DirectSolve(T), moved,
                                        Quadratics.Workspace(),
                                        plan(moved, path))
        left(again) = relativeError(A * big.(Array(Quadratics._setupSolve!(
            similar(B.to(r)), setup, moved, B.to(r), false,
            Quadratics.Workspace(); again))), big.(r))
        @test left(false) > 1e5 * ε(T)
        @test left(true) <= 1e2 * ε(T)
    end
end

@testset "a solution that lies along the stiff columns alone \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # As many stiff columns of one group as rows: what the solve leaves along
    # them, ε times the terms that cancel, is all of the solution, and one
    # step of refinement leaves as much again. No other group can cancel, so
    # that the residual alone shows it: 1.0 in Float32 at the heaviest core,
    # under :converged.
    R = real(T)
    d = R(1 // 100)
    for (n, U) in ((1, T[1.1;;]), (2, T[1.1 0.3; 0.2 0.9])),
        weight in R.((1e2, 1e-3 / ε(T), 1 / ε(T), 1e2 / ε(T)))
        q = B.to(Quadratic{T}(n; b = T[-1.3, 0.4][1:n],
                              D = Diagonal(d .* (1:n)),
                              lowRank = LowRank(U, zeros(T, n),
                                                Matrix{T}(weight * I, n, n))))
        W = B.to(rnd(Xoshiro(3), T, n, 2))
        x, Y = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs, A \ big.(Array(W))
        end
        solved, fields = solve(q), solve(q, W)
        # (A slot's solves of further columns take a path of their own.)
        L = Lagrangian(q, [DiagonalFamily(ones(T, n), zeros(T, n), ones(R, n);
                                          label = :equality)];
                       multipliers = [0.0])
        assemble!(L, 1)
        setup = SolveSetup()
        solve!(L, 1; setup)
        further = solve!(similar(W), L, 1, W; setup)
        @test relativeError(solved.x, x) <= 100 * ε(T)
        @test relativeError(moments(L, 1)[1], x) <= 100 * ε(T)
        @test relativeError(fields.x, Y) <= 100 * ε(T)
        @test relativeError(further.x, Y) <= 100 * ε(T)
        @test all(r.status === :converged && r.residual <= 16 * ε(T)
                  for r in (solved, fields, further))
    end
end

@testset "a solution smaller than its right-hand side by its columns' \
          stiffness is settled where the errors show it ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # Right-hand sides along the stiff columns, or in two rows any: x is as
    # much smaller than they are as the columns are stiff. Beyond 1/ε² the
    # solves' rounding hid what the errors held in the other directions, and
    # solutions without a digit settled; before that the errors in twice the
    # precision may be all rounding, and be zero by chance; and a solve in
    # the extended type was not held to its solution's own size.
    p = precision(real(T))
    settled = 0
    for seed in 1:(DEBUGGING ? 12 : 3), (n, m) in ((2, 1), (4, 1), (6, 2)),
        k in (p - 8, p + 10, 3p ÷ 2, 2p, (real(T) === Float32 ? 2p + 6 : 4p))
        rng = Xoshiro(100n + seed)
        small(dims...) = T <: Complex ?
            T.(complex.(rand(rng, 1:9, dims...), rand(rng, -9:9, dims...))) :
            T.(rand(rng, 1:9, dims...))
        U = small(n, m)
        D = Diagonal(real(T).(1 .+ rand(rng, 0:63, n) .// 64))
        b = n == 2 ? small(n) .- 5 : U * small(m)
        q = B.to(Quadratic{T}(n; b, D, lowRank = LowRank(
            U, zeros(T, m), Matrix{T}(real(T)(2)^k * I, m, m))))
        x = setprecision(BigFloat, 16p) do
            A, rhs = exactSystem(q)
            A \ rhs
        end
        solved = solve(q)
        @test solved.residual <= 16 * ε(T)
        isempty(solved.details) && continue
        solved.status === :unsettled && continue
        @test solved.status === :converged
        @test relativeError(solved.x, x) <= 100 * ε(T)
        settled += 1
    end
    @test settled > (DEBUGGING ? 90 : 20)
end

@testset "a right-hand side that the equalities take has the solution zero \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # As the gradient of a constraint on a coordinate that an equality holds.
    # Against zero no digit is right: what a solve leaves in its place, small
    # but with a residual as large as the columns are stiff, went from type
    # to type up to BigFloat, minutes in a session's first, and came back as
    # unsettled.
    n, stiff = 8, real(T)(real(T) === Float32 ? 1e9 : 1e15)
    for along in (:coordinates, :any)
        rng = Xoshiro(51)
        F = zeros(T, n, 2)
        F[1, 1], F[6, 2] = 1, 1
        along === :any && (F .+= T.(rand(rng, -2:2, n, 2)))
        U = rnd(rng, T, n, 2)
        V = U[1:4, :] .+ T(1 // 1000) .* rnd(rng, T, 4, 2)
        core = Matrix{T}(Diagonal(T[stiff, stiff / 3]))
        W = [F * T[1, 2] rnd(rng, T, n)]
        q = Quadratic{T}(n; b = W[:, 1], D = Diagonal(ones(T, n)),
                         blockSizes = [4, 4], lowRank = [
            LowRank(U, zeros(T, 2), core; support = [1, 2]),
            LowRank(V, zeros(T, 2), copy(core); support = [1]),
            Equalities(F, zeros(T, 2); support = [1, 2])])
        y = exactly(() -> fieldsOnS(heldReference(q), W[:, 2:2]), T)
        L = Lagrangian(B.to(q), [DiagonalFamily(
            ones(T, 4), zeros(T, 4), ones(real(T), 4); label = :equality)];
                       multipliers = [0.0])
        assemble!(L, 1)
        setup = SolveSetup()
        point, _ = solve!(L, 1; setup)
        further = solve!(similar(B.to(W)), L, 1, B.to(W); setup)
        fields = solve(B.to(q), B.to(W))
        for r in (solve(B.to(q)), point, fields, further)
            @test r.status === :converged && r.residual <= 16 * ε(T)
            @test r.details.refinement.outcome in (:settled, :extended)
            @test all(iszero, Array(r.x)[:, 1])
        end
        @test relativeError(fields.x[:, 2:2], y) <= 100 * ε(T)
        @test relativeError(further.x[:, 2:2], y) <= 100 * ε(T)
    end
end

@testset "a solution that is zero takes no round, however small its \
          right-hand side ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # Beside a stiff core of negative sign every solution is refined, and so
    # was this one: it came back unsettled, or, in BigFloat at more bits than
    # its default, not at all. (The squares of the second right-hand side are
    # under the type's range.)
    single = real(T) === Float32
    U = T[1 2; 3 -1; 2 2; 1 0; -1 3; 2 1; 0 1; 1 1]
    core = Matrix{T}(Diagonal(T[3, 1] .* real(T)(2)^(single ? 30 : 52)))
    F = zeros(T, 8, 2)
    F[1, 1], F[6, 2] = 1, 1
    q = Quadratic{T}(8; D = Diagonal(ones(T, 8)), blockSizes = [4, 4],
                     lowRank = [
        LowRank(U, zeros(T, 2), core; support = [1, 2]),
        LowRank(U[1:4, :], zeros(T, 2), -core ./ 2; support = [1]),
        Equalities(F, zeros(T, 2); support = [1, 2])])
    W = [F * T[1, 2] real(T)(2)^(single ? -100 : -660) .* (F * T[1, 2])]
    solved = solve(B.to(q), B.to(W))
    @test solved.status === :notConcave && all(iszero, Array(solved.x))
    @test solved.details.refinement.outcome !== :unsettled
    @test solved.details.refinement.rounds == 0
end

@testset "a linear part that the offsets cancel has the solution zero \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # As above, without equalities: b = UCβ in whole numbers, exactly.
    U = T[1 2; 3 -1; 2 2; 1 0; -1 3; 2 1; 0 1; 1 1]
    core = Matrix{T}(real(T)(2)^(real(T) === Float32 ? 30 : 50) * I, 2, 2)
    q = Quadratic{T}(8; b = U * (core * T[1, 2]), D = Diagonal(ones(T, 8)),
                     blockSizes = [4, 4], lowRank = [
        LowRank(U, T[1, 2], core; support = [1, 2]),
        LowRank(U[1:4, :] .+ T[1 0], zeros(T, 2), copy(core);
                support = [1])])
    solved = solve(B.to(q))
    @test solved.status === :converged && all(iszero, Array(solved.x))
    @test !haskey(solved.details, :refinement) ||
          solved.details.refinement.outcome !== :unsettled
end

@testset "a slot's solves with a group far lighter than the rest \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in union(machineTypes(B), B.name == "CPU" ? (Float32,) : ())
    # A slot's setup, which holds no rescaling, refuses what is beyond the
    # range at its heavy end alone: a multiplier near zero leaves a group
    # whose squares are below it, which is nothing beside the others.
    # (On other blocks, as those of one support are one.)
    rng, R, n = Xoshiro(41), real(T), 9
    part(group; options...) = Quadratic{T}(n; blockSizes = [5, 4],
                                           lowRank = group, options...)
    q = part(LowRank(rnd(rng, T, n), one(T)); b = rnd(rng, T, n),
             D = Diagonal(ones(R, n)))
    side = ScalarConstraint(part(LowRank(rnd(rng, T, 5), T(2);
                                         support = [1])); label = :inequality)
    L = Lagrangian(B.to(q), [side]; multipliers = [1.0])
    W = B.to(rnd(rng, T, n, 2))
    for λ in (floatmin(R) * 8, ldexp(one(R), -exponent(floatmax(R)) ÷ 2 - 9))
        placeAt!(L, 1, [Float64(λ)])
        setup = SolveSetup()
        @test Quadratics._rangeExponent(quadratic(L, 1)) !== nothing
        solved, _ = solve!(L, 1; setup)
        further = solve!(similar(W), L, 1, W; setup)
        x, Y = exactly(T) do
            A, rhs = exactSystem(quadratic(L, 1))
            A \ rhs, A \ big.(Array(W))
        end
        @test solved.status === further.status === :converged
        @test relativeError(moments(L, 1)[1], x) <= 100 * ε(T)
        @test relativeError(further.x, Y) <= 100 * ε(T)
    end
end

@testset "a solution that is lost beside a rule's block says so \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # Along as many stiff columns as rows, as above, where the refinement in
    # twice the precision does not reach.
    U(n) = Matrix{T}(I, n, n) .+ T(1 // 8) .* rnd(Xoshiro(5), T, n, n)
    lost(weight) = ruleQuadratic(
        Xoshiro(6), T; m = 3, n₂ = 2, n₃ = 2, groups = false, shift = 8.0,
        extra = sizes -> [LowRank(U(sum(sizes)), zeros(T, sum(sizes)),
                                  Matrix{T}(weight * I, sum(sizes),
                                            sum(sizes)))])
    fine, off = solve(B.to(lost(1))), solve(B.to(lost(1e6 / ε(T))))
    @test isempty(fine.details) && fine.residual <= 16 * ε(T)
    @test off.residual > 16 * ε(T) && off.status === :unsettled
    @test off.details.refinement == (cancellation = 0.0, rounds = 0,
                                     outcome = :unsettled)
end

# Exactly: the projector P onto the complement of a span's columns, and
# A = D + w·uuᴴ and its inverse there. For solves with known errors.
function onComplement(span, d, u, w)
    Z = big.(Array(span.Z))
    P = I - Z * ((Z' * Z) \ Z')
    A = Diagonal(big.(d)) + big(w) .* (big.(u) * big.(u)')
    held = P * A * P
    values, vectors = Quadratics.hermitianEigen(
        Quadratics.JuliaBackend(), Matrix((held + held') / 2))
    others = (size(Z, 2) + 1):size(Z, 1)     # all but the span's zeros
    kept = vectors[:, others]
    return (; P, A, inverse = kept * (kept' ./ values[others]))
end

# When the solves have the span's columns settled (`_wallInverse`).
settles(T) = parts -> parts.ρ² * sum(abs2, parts.V) <=
                      (ε(T) * minimum(abs, parts.λ))^2

@testset "the wall's span where the solves miss a stiff direction \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # A bordered system that has lost a column, as one that two cores of
    # opposite signs cancel on, finds nothing along it, solved once or twice.
    # The residual itself is a step of the span's columns there. (Here the
    # direction is a coordinate, in which the solves return zeros: any
    # rounding along it would be a step already.)
    rng, n = Xoshiro(3), 12
    d, u, W = real(T).(1 .+ rand(rng, n)), whole(rng, T, n), rnd(rng, T, n, 2)
    d[1], u[1], W[1, :] = 1 / ε(T), 1, zeros(T, 2)
    q = B.to(Quadratic{T}(n; D = Diagonal(d),
                          lowRank = LowRank(u, zero(T), one(real(T)))))
    span = Quadratics._wallSpan(q, B.to(W), blockPlan(q))
    inverse = exactly(() -> onComplement(span, d, u, 1).inverse, T)
    inverse[1, :] .= 0
    lossy(r, again = false) = B.to(T.(inverse * big.(Array(r))))
    Y = lossy(span.ΠW)
    start = Quadratics._wallSchur(span, Y, 0)
    @test !settles(T)(start)
    @test settles(T)(Quadratics._wallRefined(span, lossy, Y, start, 0,
                                             settles(T)))
end

@testset "the wall's span where a stiff column's rounding hides the rest \
          ($(B.name), $T)" for B in BACKENDS, T in machineTypes(B)
    # Beside a column of 2⁸⁴ the extended precision rounds A along it at
    # 10⁻⁸ of the diagonal, and the residual stays there however many rounds
    # there are. Each solve takes what lies off the column down by ε all the
    # same, which is what fields meet: the last round is kept, though its
    # residual may be the larger by chance. (The one before it had left up to
    # 2⁻²⁶ of the residual off the column, and fields were up to 10⁵ε off.)
    n = 12
    for seed in 1:8
        rng = Xoshiro(seed)
        d, u = real(T).(1 .+ rand(rng, n)), whole(rng, T, n)
        W = B.to(rnd(rng, T, n, 1))
        w = real(T)(2)^(84 - round(Int, log2(sum(abs2, u))))
        q = B.to(Quadratic{T}(n; D = Diagonal(d),
                              lowRank = LowRank(u, zero(T), w)))
        span = Quadratics._wallSpan(q, W, blockPlan(q))
        (; P, A, inverse) = exactly(() -> onComplement(span, d, u, w), T)
        rounded(r, again = false) = B.to(T.(inverse * big.(Array(r))))
        Y = rounded(span.ΠW)
        (; V) = Quadratics._wallRefined(span, rounded, Y,
                                        Quadratics._wallSchur(span, Y, 0), 0,
                                        settles(T))
        @test exactly(T) do
            r, along = P * (A * big.(V)), P * big.(u)
            rest = r - along * (along' * r) / sum(abs2, along)
            norm(rest) <= 2.0^-40 * norm(r)
        end
    end
end

@testset "the wall's span beside stiff columns of one group \
          ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # Columns apart from each other, whose terms do not cancel, at ‖A‖ from
    # 2⁻⁶/ε to 2⁶/ε of the diagonal and λ_min a hundredth of it. The span: the
    # lowest eigenvector, it off by a thousandth, and a random column. The
    # structure's solves leave ε‖A‖ of a solution along the stiff columns, and
    # the span's own columns, corrected through the same structure, kept a
    # part of that: x and the fields were off by up to all of themselves,
    # `:converged`, and the counts open or wrong. (Beside ten columns or
    # more, `:singular` or wrong from 2⁻¹²/ε on.)
    n = 21
    for (r, seeds) in (DEBUGGING ? ((1, 4), (3, 4), (12, 1)) : ((3, 1),)),
        beyond in (-6, 0, 6), seed in 1:seeds

        rng, R = Xoshiro(seed), real(T)
        U = reshape(whole(rng, T, n * r), n, r)
        weight = R(2)^(beyond - round(Int, log2(ε(T) * sum(abs2, U))))
        β = T.(-vec(sum(U; dims = 1)) ./ 2 .+ (1:r))
        d, b, W = R.(1 .+ rand(rng, n)), rnd(rng, T, n), rnd(rng, T, n, 2)
        at(shift) = Quadratic{T}(
            n; b, D = Diagonal(d .+ R(shift)), blockSizes = [7, 7, 7],
            lowRank = LowRank(U, β, Matrix{T}(Diagonal(weight .* (1:r)))))
        q, x, Y, w = exactly(T) do
            q = at(1 / 100 - minimum(heldReference(at(0)).values))
            ref = heldReference(q)
            q, onS(ref), fieldsOnS(ref, W), ref.vectors[:, argmin(ref.values)]
        end
        lowest, v = T.(w), rnd(rng, T, n)
        v .-= lowest .* dot(lowest, v)
        for span in (lowest, lowest .+ v ./ (1000 * norm(v)), rnd(rng, T, n)),
            path in (:whole, :blocks)

            plan, wall = blockPlan(q; path), B.to(span)
            solved = solve(B.to(q); plan, wall)
            fields = solve(B.to(q), B.to(W); plan, wall)
            for (result, reference) in ((solved, x), (fields, Y))
                @test result.status === :converged && result.negativeCount == 0
                @test relativeError(result.x, reference) <= 1e4 * ε(T)
            end
        end
    end
end

@testset "a solution whose terms do not cancel is left as it is \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Stiff columns of three groups, apart from each other.
    rng = Xoshiro(25)
    n = 21
    column(m, support) = (u = whole(rng, T, m);
                          LowRank(u, -sum(u) / 2 + T(1), 1; support))
    q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                          D = Diagonal(real(T).(1 .+ rand(rng, n))),
                          blockSizes = [7, 7, 7],
                          lowRank = LowRank[column(7, [1]), column(14, [1, 2]),
                                            column(21, [1, 2, 3])]))
    W = B.to(rnd(rng, T, n, 2))
    for solved in (solve(q), solve(q, W))
        @test isempty(solved.details) && solved.iterations <= 1
    end
    x = exactly(() -> onS(heldReference(q)), T)
    @test relativeError(solve(q).x, x) <= 100 * ε(T)
    # Where groups share no block, and beside a group's own equalities, from
    # whose columns its own are apart, nothing can cancel or is measured.
    among(groups...) = B.to(Quadratic{T}(
        n; b = rnd(rng, T, n), D = Diagonal(real(T).(1 .+ rand(rng, n))),
        blockSizes = [7, 7, 7], lowRank = LowRank[groups...]))
    held(support) = Equalities(whole(rng, T, 7 * length(support)), zero(T);
                               support)
    @test Quadratics._mayCancel(q)
    for apart in (among(column(7, [1]), column(14, [2, 3])),
                  among(column(14, [1, 2]), held([2]), held([3])))
        @test !Quadratics._mayCancel(apart) && isempty(solve(apart).details)
    end
    @test Quadratics._mayCancel(among(column(14, [1, 2]), held([2, 3])))
end

@testset "terms that cancel beside a heavy diagonal entry, or a light one, \
          are refined as without it ($(B.name), $T)" for
        B in BACKENDS,
        T in (precisionTypes(B)..., (DEBUGGING ? singleTypes(B) : ())...)
    # Two blocks with a stiff column each, a third column made of both whose
    # offset disagrees with theirs, and a coordinate that none of them touches.
    # The terms are weighed by the rows' own diagonal: by its largest entry
    # they were below the threshold, and x was off by 10⁻⁵ in Float64,
    # `:converged`. (The heaviest entry leaves the other rows to the direct
    # methods' small set.)
    group(u, β, core, support) =
        LowRank(T.(u), T(β), real(T)(core); support)
    function solved(q)
        x = exactly(() -> onS(heldReference(q)), T)
        solution = solve(B.to(q))
        @test solution.status === :converged
        @test relativeError(solution.x, x) <= 100 * ε(T)
        @test solution.details.refinement.outcome in (:settled, :extended)
    end
    stiff = ε(T)^(-2 / 3)
    for entry in (1, ε(T)^(-1 / 4), ε(T)^(-5 / 8))
        solved(Quadratic{T}(
            5; b = T[1, -1, 2, 1, 1], blockSizes = [2, 2, 1],
            D = Diagonal(real(T)[1, 1, 1, 2, entry]),
            lowRank = [group([1, 2], 0.25, stiff, [1]),
                       group([1, -1], 0.5, stiff, [2]),
                       group([1, 2, 1, -1], 1.75, stiff, [1, 2])]))
    end
    # A light entry, its coordinate held by a column of its own, hid them by
    # its share of D⁻¹b, which counts on its row alone: x was off by up to
    # 10⁵ε, `:converged` and not refined.
    for seed in 1:8
        rng = Xoshiro(seed)
        s, s₂ = whole(rng, T, 7), whole(rng, T, 7)
        stiff, entry = ε(T)^(-2 / 5), ε(T)^(2 / 5)
        solved(Quadratic{T}(
            15; b = whole(rng, T, 15) ./ 2^20, blockSizes = [7, 7, 1],
            D = Diagonal(real(T)[ones(14); entry]),
            lowRank = [group(s ./ 2^20, 1, stiff, [1]),
                       group(s₂ ./ 2^20, -2, 3stiff, [2]),
                       group([s; s₂] ./ 2^20, 5, 2stiff, [1, 2]),
                       group([1], 0, 1, [3])]))
    end
    # So did a coordinate of another block where x itself is large, whose
    # size counts on the group's rows alone too: beside cores that cancel x
    # was off by up to 10⁹ε, `:converged` and not refined. (In single
    # precision such a program's λ_min lies in the singular window.)
    for seed in (real(T) === Float32 ? (1:0) : (1:8))
        rng = Xoshiro(seed)
        w = real(T)(2)^(precision(real(T)) ÷ 2)
        u, t = 1 + rand(rng), real(T)(0.2 + rand(rng) / 2) / w
        solved(Quadratic{T}(
            2; b = T[1, 1], blockSizes = [1, 1],
            D = Diagonal(real(T)[1 + rand(rng), 1.02 * w * t^2]),
            lowRank = [group([u], 0, w, [1]),
                       group([u, t], 0, -w / 2, [1, 2])]))
    end
end

DEBUGGING && @testset "without a diagonal the terms are weighed against the \
                       groups that hold anything ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # The diagonal of the quadratics above as a group of its own, beside one
    # whose two equal columns cancel. That one has no weight, and against the
    # lightest group's no errors were small: nothing settled, in the working
    # precision or in any wider one, each handed the solve on to the next, and
    # it never came back.
    for name in (:parts, :near, :equality)
        rng = Xoshiro(22)
        (; q, W, x, Y) = acrossQuadratic(name, rng, T, identity)
        u = rnd(rng, T, 7)
        bare = B.to(Quadratic{T}(
            21; b = q.b, blockSizes = [7, 7, 7],
            lowRank = LowRank[acrossGroups(name, Xoshiro(22), T)[1];
                              LowRank(Matrix{T}(I, 21, 21), zeros(T, 21),
                                      Matrix{T}(q.D))
                              LowRank([u u], ones(T, 2), T[1 0; 0 -1];
                                      support = [3])]))
        for path in (:whole, :blocks)
            plan = blockPlan(bare; path)
            solved, fields = solve(bare; plan), solve(bare, B.to(W); plan)
            @test solved.status === fields.status === :converged
            @test relativeError(solved.x, x) <= 100 * ε(T)
            @test relativeError(fields.x, Y) <= 100 * ε(T)
            @test solved.details.refinement.outcome === :settled
        end
    end
end

@testset "a solution beyond the refinement's reach is solved in the extended \
          type, where that costs little ($(B.name), $T)" for
        B in BACKENDS, T in filter(T -> real(T) === Float64, B.eltypes)
    # In single precision, whose digits the same data exceed by five decades:
    # a solve in double, on the quadratic's device, without a round of
    # refinement. The small system of some is singular in single precision
    # (`:parts` with these numbers), and the counts say that A is not; beside
    # cores of opposite signs they leave it open, and are the double's.
    S = T <: Complex ? ComplexF32 : Float32
    for name in (:parts, :near, :cancel, :opposed, :equality)
        (; q, W, x, Y) = acrossQuadratic(name, Xoshiro(22), S, B.to)
        solved, fields = solve(q), solve(q, W)
        for result in (solved, fields)
            @test result.status === :converged && result.negativeCount == 0
            @test eltype(result.x) === S
            (; rounds, outcome) = result.details.refinement
            @test outcome === :extended && rounds == 0
        end
        @test relativeError(solved.x, x) <= 100 * ε(S)
        @test relativeError(fields.x, Y) <= 100 * ε(S)
        # The solves without it. (Some are right by their numbers' luck.)
        plain = solve(q; method = DirectSolve(S; refinementSteps = 0))
        name in (:near, :opposed) &&
            @test plain.status === :singular ||
                  relativeError(plain.x, x) > 1e3 * ε(S)
    end
    # Fields whose own terms do not cancel, beside others' that do: with these
    # draws some were off by 10⁻⁴ to 3 × 10⁻¹, `:converged`. A wall's span was
    # the reason in all but the third ("the wall's span beside stiff columns of
    # one group", above). There the solves may leave all of a solution along
    # the stiff columns, and what they lose of the rest does not show in the
    # terms.
    for (name, seed) in ((:equality, 3), (:equality, 11), (:equality, 18),
                         (:equality, 38), (:parts, 11), (:parts, 39))
        rng = Xoshiro(seed)
        (; q, W, Y) = acrossQuadratic(name, rng, S, B.to)
        span = B.to(rnd(rng, S, 21, 1))
        for path in (:whole, :blocks), wall in (nothing, span)
            fields = solve(q, W; plan = blockPlan(q; path), wall)
            @test fields.status === :converged
            @test relativeError(fields.x, Y) <= 100 * ε(S)
        end
    end
    # So do conjugate gradients, where cores cancel because they cannot hold
    # the columns.
    for name in (:parts, :near, :cancel, :opposed, :equality)
        (; q, W, x, Y) = acrossQuadratic(name, Xoshiro(22), S, B.to)
        method = ConjugateGradient(S; tolerance = 10 * ε(S))
        for wall in (nothing, B.to(rnd(Xoshiro(23), S, 21, 1)))
            solved = solve(q; method, wall)
            @test solved.status === :converged && eltype(solved.x) === S
            # (With a wall's span named the terms may not cancel, and beside
            # opposed cores they are the rounding of x, which may be none.)
            refinement = get(solved.details, :refinement, nothing)
            @test refinement === nothing ?
                  wall !== nothing || name === :opposed :
                  refinement.outcome === :extended
            @test relativeError(solved.x, x) <= 1e3 * ε(S)
            fields = solve(q, W; method, wall)
            @test fields.status === :converged && eltype(fields.x) === S
            @test relativeError(fields.x, Y) <= 1e3 * ε(S)
        end
    end
    # A mixed one beyond the direct methods' range (its columns' squares
    # overflow), rescaled by powers of two with its realification, whose
    # groups are not its own: a real and a complex one on the same block are
    # one there.
    rng = Xoshiro(26)
    z, u, r = whole(rng, ComplexF32, 5), whole(rng, Float32, 10),
              whole(rng, Float32, 4)
    far(u, shift, core, support) = LowRank(
        u .* 2f0^50, (-sum(u) / 2 + shift) * 2f0^50, core * 2f0^-100; support)
    q = B.to(Quadratic{Float32}(
        14; b = rnd(rng, Float32, 14), D = ones(Float32, 14),
        blockSizes = [4, 5], fields = [:real, :complex],
        lowRank = LowRank[far(z, 1f0, 1f0, [2]), far(u, 2f0, 1f0, [2]),
                          far(r, -3f0, 1f0, [1]),
                          far([r; u], 5f0, 2f0, [1, 2])]))
    x = onS(heldReference(Quadratics._realification(q)))
    solved = solve(q)
    @test solved.details.refinement.outcome === :extended
    @test relativeError(solved.x, x) <= 100 * eps(Float32)
    # One in double with a coupling between its blocks, whose stiffness no
    # refinement reaches.
    z, r, stiff = whole(rng, Float64, 10), whole(rng, Float64, 4), 2.0^40
    q = B.to(Quadratic{Float64}(
        14; b = rnd(rng, Float64, 14), D = fill(2.0, 14),
        blockSizes = [4, 5], fields = [:real, :complex],
        couplings = [PointwiseCoupling(1, 2, [1, 3], [2, 5], [0.25, -0.5im])],
        lowRank = LowRank[
            LowRank(r, -sum(r) / 2 + 1, stiff; support = [1]),
            LowRank(z, -sum(z) / 2 + 2, stiff; support = [2]),
            LowRank([r; z], -sum(r) / 2 - sum(z) / 2 + 5, stiff;
                    support = [1, 2])]))
    x = onS(heldReference(Quadratics._realification(q)))
    solved = solve(q)
    @test solved.details.refinement.outcome === :extended
    @test relativeError(solved.x, x) <= 100 * eps()
    # That solve holds each of its solutions to its errors, whatever another's
    # terms: beside cores of opposite signs 2⁹ times heavier than those above
    # one field's terms left the wider type no digits and the other's did,
    # and the other was off by up to 10⁻³. (What such cores lose goes with
    # the square of their weight, and the terms with the weight.)
    for seed in (8, 15)
        (; q, W, Y) = acrossQuadratic(:cancel, Xoshiro(seed), T, B.to;
                                      weight = 2^9)
        solved, method = Quadratics._solvedForm(q), DirectSolve(T)
        setup = Quadratics._directSetup(method, solved, Quadratics.Workspace(),
                                        blockPlan(solved; path = :whole))
        fields = Quadratics._solvedInExtended(
            method, setup, q, Quadratics._movedTo(T[], q), Array(W), Float64)
        @test fields.outcome === :extended
        @test relativeError(fields.X, Y) <= eps()
    end
    # A type that the hardware does not have is for small quadratics: a
    # large one that the rounds do not settle, whose cores of opposite signs
    # leave 2⁻¹³ of a stiffness of 10¹⁶, keeps the nearest solution, and
    # says so.
    m, p = 90, 90
    U = whole(rng, T, m * p)
    U = reshape(U, m, p)
    β = T.(-vec(sum(U; dims = 1)) ./ 2)
    core = Matrix{T}(2.0^10 * I, p, p)
    large = B.to(Quadratic{T}(
        3m; b = rnd(rng, T, 3m), D = Diagonal(real(T).(1 .+ rand(rng, 3m))),
        blockSizes = [m, m, m],
        lowRank = LowRank[LowRank([U; U], β .+ 1, core; support = [1, 2]),
                          LowRank([U; U; zero(U)], β .+ 5,
                                  (2.0^-13 - 1) .* core;
                                  support = [1, 2, 3])]))
    solved = solve(large)
    @test solved.details.refinement.outcome === :unsettled
    @test all(isfinite, Array(solved.x))
    # So does its status, with the count that classifies it or without, and
    # a slot's certificates keep it.
    @test solved.status === :unsettled && solved.negativeCount == 0
    quick = solve(large; method = DirectSolve(T; statusCounts = false))
    @test quick.status === :unsettled
    L = Lagrangian(large, Quadratics.ConstraintFamily[];
                   multipliers = real(T)[])
    assemble!(L, 1)
    solve!(L, 1)
    @test certificates(L, 1).status === :unsettled
    # And the columns that the slot solves for say it.
    W = B.to(rnd(rng, T, 3m, 2))
    @test solve!(similar(W), L, 1, W).status === :unsettled
end

DEBUGGING && @testset "an extended solve in BigFloat keeps what it does not \
                       settle ($T)" for T in (BigFloat, Complex{BigFloat})
    # The next type is BigFloat again, at twice the precision, and a solve
    # that settles in none, as of a quadratic singular in every one, would be
    # handed on without end. No error at all is asked for here, which no type
    # settles.
    (; q, x) = acrossQuadratic(:near, Xoshiro(22), T, identity)
    X = zeros(T, q.n, 1)
    solved = first(Quadratics._directSolves!(
        X, nothing, Quadratics._solvedForm(q), nothing, DirectSolve(T),
        Quadratics.Workspace(), Quadratics.Workspace(), nothing;
        given = q, accuracy = zero(real(T))))
    @test solved.details.refinement.outcome === :unsettled
    @test relativeError(X, x) <= 100 * ε(T)
end

@testset "a slot's solves are refined from its point's quadratic \
          ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # The groups of `acrossGroups`, one the objective's and the others of
    # constraints whose multipliers move.
    n = 21
    part(group; options...) = Quadratic{T}(n; blockSizes = [7, 7, 7],
                                           lowRank = group, options...)
    for (name, points) in (:parts => ([1.0, 1.0], [0.3, 7.0]),
                           :opposed => ([1.0], [0.3]))
        rng = Xoshiro(27)
        groups, _ = acrossGroups(name, rng, T)
        L = Lagrangian(B.to(part(groups[1]; b = rnd(rng, T, n),
                                 D = Diagonal(real(T).(1 .+ rand(rng, n))))),
                       [ScalarConstraint(part(group); label = :inequality)
                        for group in groups[2:end]];
                       multipliers = ones(length(groups) - 1))
        setup = SolveSetup()
        W = B.to(rnd(rng, T, n, 2))
        for λ in points
            placeAt!(L, 1, λ)
            q = quadratic(L, 1)
            x, Y = exactly(T) do
                reference = heldReference(q)
                onS(reference), fieldsOnS(reference, Array(W))
            end
            solved, _ = solve!(L, 1; setup)
            # (Cores of opposite signs that do not cancel need none.)
            refinement = get(solved.details, :refinement, nothing)
            @test refinement === nothing ? λ == [0.3] :
                  refinement.outcome in (:settled, :extended)
            @test relativeError(moments(L, 1)[1], x) <= 100 * ε(T)
            @test Array(moments(L, 1)[1]) == Array(solve(q).x)
            # Its solves of further columns, as the Hessian's, too: beside
            # cores that cancel they came back without a digit, `:converged`.
            fields = solve!(similar(W), L, 1, W; setup)
            @test fields.status === :converged
            @test relativeError(fields.x, Y) <= 100 * ε(T)
        end
    end
end

# -----------------------------------------------------------------------------
# The bases that a caller's `SolveSetup` holds from point to point
# -----------------------------------------------------------------------------

# A Lagrangian whose evaluation slot has one factor group: the objective's
# column s, those of three scalar constraints, s₂, s + s₂ and 2s, and with
# `written` a product family's two sides, the written one's column changing
# with its multiplier; with a unit diagonal family's multiplier on x's
# coordinates, held to `equalities` columns F.
function basisLagrangian(rng, T, to; n = 14, written = false,
                         F = zeros(T, n, 0))
    s, s₂ = whole(rng, T, n), whole(rng, T, n)
    column(u, shift) = LowRank(u, T(-sum(u) / 2 + shift))
    scalar(u, shift) = ScalarConstraint(
        Quadratic{T}(n; lowRank = column(u, shift)); label = :inequality)
    groups = LowRank[column(s, 1)]
    isempty(F) || push!(groups, Equalities(
        F, T.(-round.(real.(sum(F; dims = 1)[1, :]) ./ 2))))
    RealT = real(T)
    families = Any[DiagonalFamily(ones(RealT, n), zeros(T, n), ones(RealT, n);
                                  label = :equality),
                   scalar(s₂, 2), scalar(s .+ s₂, -3), scalar(2 .* s, 5)]
    written && push!(families, ProductFamily(
        ones(T, n), zeros(T, n), ones(T, n), T(-2); label = :inequality,
        weights = rand(rng, n)))
    return Lagrangian(to(Quadratic{T}(n; b = rnd(rng, T, n),
                                      lowRank = groups)), families;
                      multipliers = ones(length(families)))
end

@testset "a basis held from point to point: the solves and checks are those \
          of the point's quadratic ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    for written in (false, true), held in (false, true)
        rng = Xoshiro(12)
        F = held ? hcat(whole(rng, T, 14)) : zeros(T, 14, 0)
        L = basisLagrangian(rng, T, B.to; written, F)
        setup, slot = SolveSetup(), L.evalSlots[1]
        λ₀ = [3.0, 1.0, 1.0, 1.0, 0.5][1:(written ? 5 : 4)]
        basis, columns, writes = nothing, nothing, nothing
        for t in 1:8
            # The cores move within a factor of two, and at the last two
            # points by ten orders, first as the columns kept allow, then
            # so that a column folded onto them is far stiffer. Which of
            # the three constraints' columns the basis keeps is read off
            # it: they are alike in stiffness when it is made, so that
            # their directions decide.
            λ = λ₀ .* 2 .^ (rand(rng, length(λ₀)) .- 0.5)
            if t > 6
                kept = intersect(2:4, basis.own)
                λ[setdiff(2:4, kept)] .= t == 7 ? 1e-5 : 1e5
                λ[kept] .= (t == 7 ? (1.0, 1e5) : (1.0, 1e-5))[
                    eachindex(kept)]
            end
            placeAt!(L, 1, λ)
            solve!(L, 1; setup)
            q = quadratic(L, 1)
            # The certificates bound a step off S too, by the point's own
            # quadratic, where the form solved is the same on S alone.
            @test Quadratics._slotNormBound(L, slot, setup) ==
                  normBound(held ? q : slot.solved)
            ref, x = exactly(T) do
                ref = heldReference(q)
                ref, onS(ref)
            end
            @test relativeError(moments(L, 1)[1], x) <= 1e4 * ε(T)
            λmin = minimum(ref.values)
            checked = definiteCheck!(L, 1; setup)
            @test abs(checked.λ - λmin) <= 1e4 * ε(T) * max(λmin, 1)
            # The basis of the fixed columns stays while it serves the
            # cores, and is made again where it does not.
            hold = setup.bases[1][1]
            2 < t < 8 && @test hold.basis === basis
            t == 8 && @test hold.basis !== basis
            basis = hold.basis
            # The columns that the assembly changes, a product family's
            # written one, are known from the second point on.
            U = Array(q.lowRank[1].U)
            t == 2 && (writes = [U[:, j] != columns[:, j] for j in axes(U, 2)])
            t == 1 || @test hold.written == writes
            t == 2 && @test count(writes) == written
            columns = U
            # Conjugate gradients on the same form.
            t > 6 && continue                   # (soft cores beside stiff)
            solved, _ = solve!(L, 1; setup, method = iterating(T))
            @test relativeError(moments(L, 1)[1], x) <=
                  allowance(q, solved, T)
        end
    end
end

@testset "a setup carries a basis once a column depends on others \
          (`holdsBasis`, $(B.name))" for B in BACKENDS
    rng, T, n = Xoshiro(20), Float64, 14
    s, s₂ = whole(rng, T, n), whole(rng, T, n)
    @test !holdsBasis(SolveSetup())
    for (U, carried) in ((hcat(s, s₂), false), (hcat(s, s₂, s .+ s₂), true))
        L = Lagrangian(
            B.to(groupQuadratic(rng, T, U,
                                coreOf(:dense, rng, T, size(U, 2)))),
            [DiagonalFamily(ones(T, n), zeros(T, n), ones(T, n);
                            label = :equality)]; multipliers = [1.0])
        setup = SolveSetup()
        for λ in (1.0, 1.5)
            placeAt!(L, 1, [λ])
            solve!(L, 1; setup)
            @test holdsBasis(setup) == carried
        end
    end
end

@testset "a group whose core no multiplier moves is folded and decomposed \
          once ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # The objective's columns depend on each other, or on the equality beside
    # them, and only the diagonal moves from point to point; with offsets
    # that agree the group on its basis is undecomposed at the first point.
    n = 14
    for beside in (false, true), agree in (false, true)
        rng = Xoshiro(18)
        s, s₂, f = whole(rng, T, n), whole(rng, T, n), whole(rng, T, n)
        U = beside ? hcat(s, s₂, s .- s₂ .+ f) : hcat(s, s₂, s .+ s₂)
        o = T.(rand(rng, 0:1, n))
        β, φ = -(U' * o), T[-(f' * o)]
        agree || (β[3] += 1000)
        equalities = beside ? [Equalities(hcat(f), φ)] : LowRank[]
        L = Lagrangian(
            B.to(Quadratic{T}(n; b = rnd(rng, T, n), lowRank = LowRank[
                LowRank(U, β, coreOf(:dense, rng, T, 3)), equalities...])),
            [DiagonalFamily(ones(real(T), n), zeros(T, n), ones(real(T), n);
                            label = :equality)]; multipliers = [1.0])
        setup, slot = SolveSetup(), L.evalSlots[1]
        function heldAt(λ; methods = (DirectSolve(T),))
            placeAt!(L, 1, [λ])
            q = quadratic(L, 1)
            ref, x = exactly(T) do
                ref = heldReference(q)
                ref, onS(ref)
            end
            for method in methods
                solved, _ = solve!(L, 1; setup, method)
                @test relativeError(moments(L, 1)[1], x) <=
                      allowance(q, solved, T)
            end
            λmin = minimum(ref.values)
            checked = definiteCheck!(L, 1; setup)
            @test abs(checked.λ - λmin) <= 1e4 * ε(T) * max(λmin, 1)
            @test sameFunction(slot.solved, q, T, ref; tol = 1000)
            folded = setup.bases[1][1].folded
            @test slot.solved.lowRank[1] === folded.form.group
            return folded
        end
        first_, second = heldAt(1.0), heldAt(1.5)
        @test !first_.decomposed && second.decomposed
        @test isdiag(Array(first_.form.group.C)) == !agree
        @test isdiag(Array(second.form.group.C))
        third = heldAt(1.25; methods = (DirectSolve(T), iterating(T)))
        @test third === second
        # The same columns with another core, and on other blocks, are others.
        L.objective.lowRank[1].C .*= 2
        fourth = heldAt(1.25)
        @test !fourth.decomposed && fourth.columns === second.columns
        @test heldAt(1.5).decomposed
    end
end

@testset "one setup between programs whose groups differ by their blocks \
          alone ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    rng = Xoshiro(19)
    n = 9
    s, s₂ = whole(rng, T, n), whole(rng, T, n)
    U, C = hcat(s, s₂, s .+ s₂), coreOf(:dense, rng, T, 3)
    setup = SolveSetup()
    onBlocks(; parts...) = Quadratic{T}(2n; blockSizes = [n, n], parts...)
    diagonal = Diagonal(real(T).(1 .+ rand(rng, 2n)))
    programs = [Lagrangian(
        B.to(onBlocks(; b = rnd(rng, T, 2n),
                      lowRank = LowRank(U, zeros(T, 3), C; support = [k]))),
        [ScalarConstraint(onBlocks(; D = diagonal); label = :equality)];
        multipliers = [1.0]) for k in 1:2]
    for t in 1:3, L in programs
        placeAt!(L, 1, [1.0 + t / 4])
        solve!(L, 1; setup)
        x = exactly(() -> onS(heldReference(quadratic(L, 1))), T)
        @test relativeError(moments(L, 1)[1], x) <= 1e4 * ε(T)
    end
end

@testset "a kept Gram matrix has the places and the rows of its own groups \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # From `_KEPT_GRAM_COLUMNS` columns the caller's setup keeps the Gram
    # matrix of the groups on their bases, of which the first may have a
    # column less than in the quadratic assembled next; and the same columns
    # on other blocks have other products with each other.
    rng = Xoshiro(21)
    h, r = 48, Quadratics._KEPT_GRAM_COLUMNS ÷ 2
    sizes = [h, h, 16]
    n = sum(sizes)
    group(U, support) = LowRank(U, zeros(T, size(U, 2)), coreOf(
        :dense, Xoshiro(size(U, 2)), T, size(U, 2)); support)
    V, W = rnd(rng, T, n, r), rnd(rng, T, 16, 4)
    onBlocks(; parts...) = Quadratic{T}(n; blockSizes = sizes, parts...)
    diagonal, b = Diagonal(real(T).(1 .+ rand(rng, n))), rnd(rng, T, n)
    for leaves in (true, false)
        U = rnd(rng, T, h, r)
        # (Of few digits, so that the sum is exact.)
        leaves && (U[:, 1:2] .= round.(2^10 .* U[:, 1:2]) ./ 2^10;
                   U[:, end] .= U[:, 1] .+ U[:, 2])
        programs = [Lagrangian(
            B.to(onBlocks(; b, lowRank = [group(U, [k]), group(V, 1:3),
                                          group(W, [3])])),
            [ScalarConstraint(onBlocks(; D = diagonal); label = :equality)];
            multipliers = [1.0], blockPath = :whole) for k in 1:2]
        setup = SolveSetup()
        for (t, L) in enumerate(programs[[1, 1, 2, 2]])
            slot = L.evalSlots[1]
            placeAt!(L, 1, [1.0 + t / 4])
            q = quadratic(L, 1)
            for g in 2:(t == 1 ? 1 : 3)
                known = Quadratics._knownGram(setup.keptGram, q, [g])
                own = big.(Array(q.lowRank[g].U))
                @test relativeError(known, own' * own) <= 100 * ε(T)
            end
            solve!(L, 1; setup)
            @test relativeError(moments(L, 1)[1], Array(solve(q).x)) <=
                  1e4 * ε(T)
            @test size(slot.solved.lowRank[1].U, 2) == r - leaves
            @test slot.solved.lowRank[2] === q.lowRank[2]
            @test Quadratics._slotNormBound(L, slot, setup) ==
                  normBound(slot.solved)
        end
    end
end

@testset "a held basis is checked against what it was made of \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # One `SolveSetup` between programs whose groups have the same shapes:
    # other columns, other offsets and other equalities each have the basis
    # made again, and the results are those of the program solved.
    rng = Xoshiro(13)
    F, G = hcat(whole(rng, T, 14)), hcat(whole(rng, T, 14))
    programs = [basisLagrangian(Xoshiro(seed), T, B.to; F = columns)
                for (seed, columns) in ((14, F), (14, G), (15, G), (14, F))]
    setup = SolveSetup()
    for L in programs
        placeAt!(L, 1, [3.0, 1.0, 1.0, 1.0])
        solve!(L, 1; setup)
        @test setup.projector === L.projector
        x = exactly(() -> onS(heldReference(quadratic(L, 1))), T)
        @test relativeError(moments(L, 1)[1], x) <= 1e4 * ε(T)
    end
    # A change of one offset alone, written into the slot's own group.
    L = basisLagrangian(Xoshiro(14), T, B.to)
    placeAt!(L, 1, [3.0, 1.0, 1.0, 1.0])
    solve!(L, 1; setup)
    basis = setup.bases[1][1].basis
    group, holds = only(quadratic(L, 1).lowRank), setup.bases[1]
    β = Array(group.β)
    β[end] += 1000
    changed = Quadratic{T}(14; D = quadratic(L, 1).D, lowRank = LowRank(
        group.U, B.to(β), group.C))
    p = Quadratics._onColumnBasis(changed; holds)
    @test holds[1].basis !== basis && holds[1].written == (1:4 .== 4)
    @test sameFunction(p, changed, T)
end

@testset "a changed column joins a held basis only where its offset keeps \
          its digits ($(B.name), $T)" for B in BACKENDS, T in precisionTypes(B)
    # Two columns near each other whose offsets differ leave a short column
    # with an offset of its own in the basis that is held. A column written
    # along it, far longer, would stand on it as so many times that offset,
    # which cancel: the basis is made again of all of them.
    rng = Xoshiro(26)
    n, k = 12, precision(real(T)) ÷ 2
    s, v = whole(rng, T, n) ./ 2^20, whole(rng, T, n) ./ 2^20
    group(t, βt) = LowRank(hcat(s, s .+ v ./ real(T)(2)^k,
                                v .* t .+ s ./ 2^12),
                           T[1, 3, βt], Matrix{T}(Diagonal(T[2^20, 2^20, 1])))
    D, b = Diagonal(real(T).(1 .+ rand(rng, n))), rnd(rng, T, n)
    holds = Dict{Int, Quadratics._HeldBasis}()
    for (t, βt) in ((1, 1 / 2), (1 / 2, 1 / 4), (1 / 4, 1 / 3), (3 / 4, 2))
        q = B.to(Quadratic{T}(n; D, b, lowRank = group(t, βt)))
        p = Quadratics._onColumnBasis(q; holds)
        @test holds[1].written == (t == 1 ? falses(3) : (1:3 .== 3))
        @test sameFunction(p, q, T)
        x = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs
        end
        @test relativeError(solve(p).x, x) <= 1e3 * ε(T)
    end
end

DEBUGGING &&
@testset "one setup beside two slots: each keeps its own point's Gram \
          matrix and norm ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # From `_KEPT_GRAM_COLUMNS` columns the caller's setup keeps copies of the
    # groups that its Gram matrix is of, which the next slot assembled with
    # it writes; the first slot's bound on ‖A‖ stays its own.
    rng = Xoshiro(16)
    r = Quadratics._KEPT_GRAM_COLUMNS
    n = 2r
    U = rnd(rng, T, n, r)
    scalar = ScalarConstraint(Quadratic{T}(n; lowRank = LowRank(
        U, zeros(T, r), Matrix{T}(Diagonal(1 .+ rand(rng, r)))));
        label = :inequality)
    L = Lagrangian(B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                                     D = ones(real(T), n))), [scalar];
                   multipliers = [1.0])
    setup = SolveSetup()
    placeAt!(L, 1, [1.0])
    solve!(L, 1; setup)
    kept = setup.keptGram
    @test kept !== nothing && L.evalSlots[1].gram.gram === kept.gram
    placeAt!(L, 2, [3.0])
    solve!(L, 2; setup)
    # (The columns stay: one Gram matrix, each slot with its own cores.)
    @test setup.keptGram.gram === kept.gram
    for slot in L.evalSlots
        @test Quadratics._slotNormBound(L, slot, setup) ==
              normBound(slot.quadratic)
    end
end

DEBUGGING &&
@testset "the Gram matrix of a group on its basis, kept from point to point \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # Max-Cut's form with level one's families: as many orthonormal columns
    # as rows, onto which every column of a family is folded, and leaves, at
    # each point. The caller's setup keeps the Gram matrix of the form solved,
    # whose norm the solve and the certificates take, while its columns stay.
    rng = Xoshiro(17)
    n = Quadratics._KEPT_GRAM_COLUMNS + 6
    s = Float64.(rand(rng, 1:2^12, n))
    _, families = levelOne(rng, T, s, floor(sum(s) / 2) + 1; l = 2.0, u = 4.0)
    V = Matrix(qr(randn(rng, n, n)).Q)
    λ = [3.0, 0.02, 0.01, 0.03, 0.01, 0.001]
    L = Lagrangian(B.to(Quadratic{T}(n; b = rnd(rng, T, n), lowRank = LowRank(
                       T.(V), zeros(T, n),
                       Matrix{T}(Diagonal(-rand(rng, n)))))),
                   families; multipliers = λ)
    slot, setup = L.evalSlots[1], SolveSetup()
    function solvedAt(λ)
        placeAt!(L, 1, λ)
        solve!(L, 1; setup)
        q, p = quadratic(L, 1), slot.solved
        @test size(only(q.lowRank).U, 2) > n == size(only(p.lowRank).U, 2)
        x = exactly(T) do
            A, rhs = exactSystem(q)
            A \ rhs
        end
        @test relativeError(moments(L, 1)[1], x) <= 1e3 * ε(T)
        @test setup.setup.systems.normA == normBound(p) ==
              Quadratics._slotNormBound(L, slot, setup)
        @test isequal(Array(setup.keptGram.gram), Array(
                      Quadratics._groupsGram(copy(p), slot.blockPlan).gram))
        for method in (InertiaCount(T), DirectEigen(T))
            checked = definiteCheck!(L, 1; method, setup)
            alone = definiteCheck(copy(p); method)
            @test checked.status === alone.status &&
                  checked.negativeCount == alone.negativeCount
        end
        return setup.keptGram
    end
    formed = solvedAt(λ)
    # The binary family's multiplier moves the diagonal alone.
    λ[1] = 2.5
    @test solvedAt(λ) === formed
    for (f, value) in ((6, 0.003), (2, 0.04), (1, 2.75))
        λ[f] = value
        solvedAt(λ)
    end
end
