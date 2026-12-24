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
        U′ = big.(Array(Quadratics._basisColumns(B.to(U), basis)))
        lengths, sizes = norm.(eachcol(U′)), norm.(eachcol(U))
        missed = big.(U) .- U′ * big.(basis.R)
        @test all(norm.(eachcol(missed)) .<=
                  ε(T) .* (abs.(basis.R)' * lengths))
        V′ = U′ ./ lengths'
        off = missed .- V′ * (V′ \ missed)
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

@testset "a folded group's columns and core stay in a type's range \
          ($(B.name), $T)" for B in BACKENDS,
        T in filter(T -> real(T) in (Float32, Float64), B.eltypes)
    # A long pair with a small core and a short column with a large one, each
    # no stiffer than 2²⁰: by the largest entries alone the group lies beyond
    # what the direct methods hold unscaled, on its basis it does not.
    rng = Xoshiro(25)
    n, k = 10, Quadratics._rangeLimit(real(T)) ÷ 8
    s, v = whole(rng, T, n), whole(rng, T, n)
    scale(e) = real(T)(2)^e
    U = hcat(s, 2 .* s, v .* scale(-2k)) .* scale(k - 20)
    C = Matrix{T}(Diagonal(T[scale(-2k + 20), scale(-2k + 20),
                             scale(2k + 20)]))
    q = groupQuadratic(rng, T, U, C)
    p = Quadratics._onColumnBasis(B.to(q))
    beyond(q) = Quadratics._rangeExponents(q) != (0, [0])
    @test beyond(B.to(q)) && !beyond(p)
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

@testset "cores that cancel on equal columns leave their linear part \
          ($(B.name), $T)" for B in BACKENDS, T in B.eltypes
    # −|sᴴx|² + |sᴴx + 1|² = 2Re(sᴴx) + 1: no column is left, the linear part
    # is in b and the constant in c, exactly; beside a column of its own the
    # cancelling pair leaves, and the column stays as it is.
    rng = Xoshiro(3)
    n = 9
    s, v = whole(rng, T, n), whole(rng, T, n)
    b = whole(rng, T, n)
    q = B.to(Quadratic{T}(n; b, lowRank = LowRank(hcat(s, s), T[0, 1],
                                                  T[1 0; 0 -1])))
    p = Quadratics._onColumnBasis(q)
    @test Array(p.b) == b .+ s && p.c == 1
    @test iszero(Array(only(p.lowRank).U)) && iszero(Array(only(p.lowRank).C))
    q = B.to(Quadratic{T}(n; b, lowRank = LowRank(hcat(s, v, s), T[0, 3, 1],
                                                  Diagonal(T[1, 2, -1]))))
    p = Quadratics._onColumnBasis(q)
    @test Array(p.b) == b .+ s && p.c == 1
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
    # compared with its realification's exact reference.
    S = Complex{T}
    sizes, kinds = [4, 5], [:real, :complex]
    rows = 4 + 2 * 5
    offsets(U, S) = S.([-sum(U[:, j]) / 2 + j for j in axes(U, 2)])
    for equalities in (DEBUGGING ? (:none, :complex, :real, :both) : (:both,)),
        name in (:sum, :cancel)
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
                    Matrix{T}(I, 3, 3); support = [1]),
            # A real group on the complex block's coordinates (Re, Im).
            LowRank(hcat(u, equalities === :none ? 2 .* u : u .+ g),
                    offsets(hcat(u, u), T), Matrix{T}(I, 2, 2);
                    support = [2])]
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
        @test sameFunction(Quadratics._solvedForm(q), whole_, T, ref;
                           tol = 1e3)
        for method in (DirectSolve(T), iterating(T))
            solved, fields = solve(q; method), solve(q, W; method)
            @test relativeError(solved.x, x) <= allowance(whole_, solved, T)
            @test relativeError(fields.x, Y) <= allowance(whole_, fields, T)
        end
        λ = minimum(ref.values)
        @test abs(definiteCheck(q).λ - λ) <= 1e4 * ε(T) * max(abs(λ), 1)
    end
end

# -----------------------------------------------------------------------------
# Columns of different groups
# -----------------------------------------------------------------------------

# Groups on blocks of seven whose columns depend on each other across them,
# with offsets that no point meets all at once, and how many of the columns
# are apart: a column on each of two blocks and their sum on both; the same
# but for a small part; one on two blocks and its opposite on three; a sum
# beside one part, the other held as an equality.
function acrossGroups(name, rng, T)
    s₁, s₂, v = whole(rng, T, 7), whole(rng, T, 7), whole(rng, T, 7)
    both, off = [s₁; s₂], zeros(T, 7)
    column(u, shift, core, support) =
        LowRank(u, -sum(u) / 2 + T(shift), core; support)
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
    name === :equality &&
        return LowRank[first_, column(both, 5, 2, [1, 2]),
                       Equalities(s₂, -sum(s₂) / 2; support = [2])], 1
    error("no groups $name")
end

@testset "conjugate gradients: stiff columns of different groups that \
          depend on each other ($(B.name), $T)" for
        B in BACKENDS, T in precisionTypes(B)
    # The basis is of each group's columns, and conjugate gradients hold the
    # stiff columns of all of them, on a basis of theirs (`_stiffColumns`).
    # As they were given none was held, and x was wrong by 80%, :converged.
    n = 21
    for name in (DEBUGGING ? (:parts, :near, :cancel, :equality) :
                             (:parts, :cancel))
        rng = Xoshiro(21)
        groups, rank = acrossGroups(name, rng, T)
        q = B.to(Quadratic{T}(n; b = rnd(rng, T, n),
                              D = Diagonal(real(T).(1 .+ rand(rng, n))),
                              blockSizes = [7, 7, 7], lowRank = groups))
        W = B.to(rnd(rng, T, n, 2))
        ref, x, Y = exactly(T) do
            ref = heldReference(q)
            ref, onS(ref), fieldsOnS(ref, Array(W))
        end
        # (Held in the wide types too, whose own stiffness is higher.)
        method = iterating(T; stiffness = inv(sqrt(eps())))
        # With a wall's span named, whose part is read beside them.
        for wall in (nothing, B.to(rnd(rng, T, n, 1)))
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
            # so that a column folded onto them is far stiffer.
            λ = λ₀ .* 2 .^ (rand(rng, length(λ₀)) .- 0.5)
            t > 6 && (λ[2:4] .= (1e-5, 1.0, 1e5)[t == 7 ? [1, 2, 3] :
                                                 [3, 2, 1]])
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
