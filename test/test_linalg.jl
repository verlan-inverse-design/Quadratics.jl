# Tests for src/linalg: the pipelines are checked against each other, against
# LinearAlgebra where it applies, and against residuals where it does not
# (eigendecompositions in BigFloat).

const MACHINE_TYPES = (Float32, Float64, ComplexF32, ComplexF64)
const DOUBLE_TYPES = (Twice64, Complex{Twice64})  # double-double: pure Julia
const HOST_BACKENDS = (CPU_BACKENDS..., JuliaBackend())

randomHermitianPD(rng, T, n) = (M = rnd(rng, T, n, n); M * M' + n * I)

# The host backends with the element types each one supports.
hostCases(types) = [(backend, T) for backend in HOST_BACKENDS for T in types
                    if backend isa JuliaBackend || T <: Quadratics._FaerTypes]

@testset "backend selection" begin
    A, x = randn(4, 3), randn(4)
    cpu = cpuBackend()  # faer, unless QUADRATICS_CPU_BACKEND says lapack
    @test cpu isa Union{FaerBackend, LapackBackend}
    @test linearAlgebraBackend(A) === cpu
    @test linearAlgebraBackend(A', x) === cpu
    @test linearAlgebraBackend(transpose(A), x) === cpu
    @test linearAlgebraBackend(view(A, 1:2:3, :), x[1:2]) === cpu
    @test linearAlgebraBackend(ComplexF32.(A)) === cpu
    # BigFloat: pure Julia
    @test linearAlgebraBackend(big.(A)) isa JuliaBackend
    # double-double: pure Julia
    @test linearAlgebraBackend(Twice64.(A)) isa JuliaBackend
    # mixed element types
    @test linearAlgebraBackend(A, Float32.(x)) isa JuliaBackend
    # integers
    @test linearAlgebraBackend(rand(1:3, 3, 3)) isa JuliaBackend
    @test linearAlgebraBackend(JLArray(A), JLArray(x)) isa DeviceBackend
    @test linearAlgebraBackend(JLArray(A)', JLArray(x)) isa DeviceBackend
    # The falls to the reference that no element type asked for are counted
    # by their cause (developer notes §8, "The falls to the reference"):
    # machine floats whose types differ, or in an array that is not strided.
    # The reference's own types, integers and the other backends are not.
    falls() = (Quadratics._referenceFalls.mixed[],
               Quadratics._referenceFalls.unstrided[])
    before = falls()
    for arrays in ((A,), (A', x), (big.(A),), (Twice64.(A), x),
                   (rand(1:3, 3, 3),), (JLArray(A), JLArray(x)))
        linearAlgebraBackend(arrays...)
    end
    @test falls() == before
    @test linearAlgebraBackend(A, complex.(x)) isa JuliaBackend
    @test linearAlgebraBackend(Float32.(A), x) isa JuliaBackend
    @test falls() == before .+ (2, 0)
    @test linearAlgebraBackend(view(A, [1, 3], :), x) isa JuliaBackend
    @test falls() == before .+ (2, 1)
    # The switch: process-wide, returning the previous backend.
    other = cpu isa FaerBackend ? LapackBackend() : FaerBackend()
    @test setCPUBackend!(other) === cpu
    @test cpuBackend() === other && linearAlgebraBackend(A) === other
    @test setCPUBackend!(cpu) === other
    @test cpuBackend() === cpu
end

DEBUGGING &&
@testset "the CPU backend at load" begin
    # From QUADRATICS_CPU_BACKEND ("" when it is not set) and whether faer's
    # library is built: the backend named, and otherwise faer where the
    # library is built and LAPACK where it is not, the install without Rust
    # (developer notes §8). A choice of faer stands without the library.
    choose = Quadratics._cpuBackendFor
    built = Quadratics._faerLibraryBuilt()
    @test choose("", true) === FaerBackend()
    @test choose("", false) === LapackBackend()
    for library in (true, false)
        @test choose("faer", library) === FaerBackend()
        @test choose("FAER", library) === FaerBackend()
        @test choose("lapack", library) === LapackBackend()
        @test choose("LAPACK", library) === LapackBackend()
        @test_throws "must be \"faer\" or \"lapack\"" choose("mkl", library)
    end
    # The module chose so when it loaded (the testsets before this one leave
    # the backend as they found it), and chooses at every load, from the
    # environment and the library of the time: never in the precompiled
    # image.
    @test cpuBackend() ===
          choose(get(ENV, "QUADRATICS_CPU_BACKEND", ""), built)
    previous = cpuBackend()
    try
        for (value, expected) in (("lapack", LapackBackend()),
                                  ("faer", FaerBackend()),
                                  (nothing, choose("", built)))
            withenv(Quadratics.__init__, "QUADRATICS_CPU_BACKEND" => value)
            @test cpuBackend() === expected
        end
    finally
        setCPUBackend!(previous)
    end
    # faer's routines run where its library is built, and where it is not,
    # selected anyway, say so and name the way out.
    A = randn(Xoshiro(27), 3, 3)
    if built
        @test multiply(FaerBackend(), A, A) ≈ A * A
    else
        @test_throws "faer library is not built" multiply(FaerBackend(), A, A)
        @test_throws "LapackBackend()" solveLU(FaerBackend(), A, A)
    end
end

DEBUGGING &&
@testset "LAPACK: operands BLAS cannot read are copied, and counted" begin
    # BLAS needs unit stride down the columns; anything else would go to
    # Julia's generic loops, so it is copied first. The solvers never need it
    # (checked in test_blockedSolve.jl).
    rng = Xoshiro(26)
    backend = LapackBackend()
    for T in MACHINE_TYPES
        tol = tolerance(T)
        A, B = rnd(rng, T, 6, 3), rnd(rng, T, 6, 4)
        copies = Quadratics._blasCopies[]
        C = multiply(backend, A', B)  # adjoints and plain matrices: no copy
        c = multiply(backend, A', B[:, 1])
        V = multiply(backend, view(A, 2:5, :), B[1:3, 1:2])
        @test Quadratics._blasCopies[] == copies
        @test C ≈ A' * B rtol = tol
        @test c ≈ A' * B[:, 1] rtol = tol
        @test V ≈ A[2:5, :] * B[1:3, 1:2] rtol = tol
        strided = view(A, 1:2:5, :)   # stride 2 down the columns
        @test multiply(backend, strided', B[1:2:5, :]) ≈
              A[1:2:5, :]' * B[1:2:5, :] rtol = tol
        @test Quadratics._blasCopies[] == copies + 1
        out = zeros(T, 8, 4)
        # the output, written through a copy
        multiply!(backend, view(out, 1:2:8, :), A[1:4, :], B[1:3, :], 2, 0)
        @test out[1:2:8, :] ≈ 2 * (A[1:4, :] * B[1:3, :]) rtol = tol
        @test all(iszero, out[2:2:8, :])
        @test Quadratics._blasCopies[] == copies + 2
        @test innerProduct(backend, A, A) ≈ dot(A, A) rtol = tol
    end
end

DEBUGGING &&
@testset "products: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat))
    rng = Xoshiro(20)
    A, B, x = rnd(rng, T, 5, 3), rnd(rng, T, 5, 4), rnd(rng, T, 5)
    tol = tolerance(T)
    @test multiply(backend, A', B) ≈ A' * B rtol = tol
    @test multiply(backend, transpose(A), B) ≈ transpose(A) * B rtol = tol
    @test multiply(backend, B', A) ≈ B' * A rtol = tol
    @test multiply(backend, A', x) ≈ A' * x rtol = tol
    @test multiply(backend, A, multiply(backend, A', B)) ≈
          A * (A' * B) rtol = tol

    # α and β: β = 0 overwrites without reading, β = 1 accumulates.
    C = fill(T(NaN), 3, 4)
    @test multiply!(backend, C, A', B, 2, 0) ≈ 2 * (A' * B) rtol = tol
    C0 = rnd(rng, T, 3, 4)
    @test multiply!(backend, copy(C0), A', B, 1, 1) ≈ A' * B + C0 rtol = tol
    @test multiply!(backend, copy(C0), A', B, -0.5, 0.25) ≈
          -0.5 * (A' * B) + 0.25 * C0 rtol = tol

    # Strided views with non-unit strides, as operands and as destination.
    wide = rnd(rng, T, 9, 8)
    V = view(wide, 1:2:9, 2:2:8)  # 5 × 4, strides (2, 18)
    @test multiply(backend, A', V) ≈ A' * Matrix(V) rtol = tol
    Cv = view(zeros(T, 7, 9), 2:4, 1:2:7)
    multiply!(backend, Cv, A', B, 1, 0)
    @test Cv ≈ A' * B rtol = tol

    # A destination that shares memory with an operand, also through an
    # adjoint and with β ≠ 0 (the operand is copied before C is scaled).
    S = rnd(rng, T, 3, 3)
    expected = S * S
    @test multiply!(backend, S, S, copy(S), 1, 0) ≈ expected rtol = tol
    S, R = rnd(rng, T, 3, 3), rnd(rng, T, 3, 3)
    expected = S' * R + 2 * S
    @test multiply!(backend, S, S', R, 1, 2) ≈ expected rtol = tol

    # Empty inner dimension.
    @test multiply!(backend, ones(T, 2, 2), zeros(T, 2, 0), zeros(T, 0, 2),
                    1, 3) == fill(T(3), 2, 2)
    @test_throws DimensionMismatch multiply(backend, A, B)

    @test within(innerProduct(backend, x, x), dot(x, x)) rtol = tol
    @test within(innerProduct(backend, A, A), dot(A, A)) rtol = tol
    @test within(innerProduct(backend, V, V),
                 dot(Matrix(V), Matrix(V))) rtol = tol
    @test_throws DimensionMismatch innerProduct(backend, A, B)
end

@testset "twice Float64's precision: the words of the proven networks, the \
          bounds the certified counts take, and IEEE's special values" begin
    # `Twice64` is a pair of Float64s with the supplier's arithmetic on
    # finite numbers, and the certified counts rest on what its operations
    # round by (developer notes §8, "The extended type's arithmetic"): a sum
    # within 2u²(1 + 2u) and a product within 8u², the bounds proven for
    # networks whose error-free sums take six operations, where the
    # supplier takes some in three; a reciprocal and a quotient within 10u²
    # and 24u², by the count of its operations; and the fused multiply–add
    # within u². Held here against those networks written out, word for
    # word, and against BigFloat, on operands that are ordinary, near each
    # other's negative, and graded.
    X, words, u = Twice64, Quadratics._words, 2.0^-53
    twoSum(a, b) = (s = a + b; a′ = s - b; b′ = s - a′;
                    (s, (a - a′) + (b - b′)))
    function provenSum(x, y)
        (x₀, x₁), (y₀, y₁) = words(x), words(y)
        (a, b), (c, d) = twoSum(x₀, y₀), twoSum(x₁, y₁)
        a, c = twoSum(a, c)
        return twoSum(a, (b + d) + c)
    end
    function provenProduct(x, y)
        (x₀, x₁), (y₀, y₁) = words(x), words(y)
        q = x₀ * y₀
        return twoSum(q, fma(x₀, y₀, -q) + (x₀ * y₁ + x₁ * y₀))
    end
    rng = Xoshiro(53)
    # A number with the first word x₀: its second word zero, at half a unit
    # in x₀'s last place, or smaller by up to sixty binades.
    function withSecond(x₀)
        kind = rand(rng, 1:3)
        x₁ = kind == 1 ? 0.0 :
             rand(rng, (-1, 1)) * eps(x₀) *
             (kind == 2 ? 0.5 : 2.0^-rand(rng, 1:60) * (1 + rand(rng)) / 2)
        return X(x₀) + (x₀ + x₁ == x₀ ? x₁ : 0.0)
    end
    first() = (1 + rand(rng)) * 2.0^rand(rng, -30:30) * rand(rng, (-1, 1))
    second(x₀, class) =
        class === :ordinary ? first() :
        class === :near ? -x₀ + rand(rng, -4:4) * eps(x₀) :
        class === :cancelling ? -x₀ * (1 + 2.0^-rand(rng, 1:52)) :
        x₀ * 2.0^-rand(rng, 1:220) * (1 + rand(rng))
    unit = big(2.0)^-106
    off(got, exact) = iszero(exact) ? 0.0 :
                      Float64(abs(big(got) - exact) / abs(exact) / unit)
    sameWords, normalized = true, true
    worst = Dict(name => 0.0 for name in (:sum, :product, :reciprocal,
                                           :quotient, :fused))
    setprecision(BigFloat, 600) do
        for class in (:ordinary, :near, :cancelling, :graded), _ in 1:1500
            x₀ = first()
            y₀ = second(x₀, class)
            iszero(y₀) && continue
            x, y = withSecond(x₀), withSecond(y₀)
            bx, by = big(x), big(y)
            sameWords &= (iszero(x + y) || words(x + y) == provenSum(x, y)) &&
                         words(x * y) == provenProduct(x, y)
            for z in (x + y, x * y, inv(y), x / y)
                normalized &= words(z)[1] + words(z)[2] == words(z)[1]
            end
            worst[:sum] = max(worst[:sum], off(x + y, bx + by))
            worst[:product] = max(worst[:product], off(x * y, bx * by))
            worst[:reciprocal] = max(worst[:reciprocal], off(inv(y), inv(by)))
            worst[:quotient] = max(worst[:quotient], off(x / y, bx / by))
            z = -(x * y) * (1 + X(2.0^-rand(rng, 1:90)))
            worst[:fused] = max(worst[:fused],
                                off(fma(x, y, z), bx * by + big(z)))
        end
    end
    @test sameWords && normalized
    @test worst[:sum] <= 2 * (1 + 2u) && worst[:product] <= 8
    @test worst[:reciprocal] <= 10 && worst[:quotient] <= 24
    @test worst[:fused] <= 1
    # Outside the finite numbers, and at zero, an operation returns what
    # Float64's returns on the same values (the supplier's own return NaN
    # for most of these): the package's sentinels are infinities, an
    # equality's column has an infinite weight whose reciprocal is zero,
    # and an overflow is read as one.
    special = (0.0, -0.0, 1.0, -2.5, floatmax(Float64), -floatmax(Float64),
               Inf, -Inf, NaN)
    asFloat64 = true
    for a in special, b in special
        for op in (+, -, *, /, max, min)
            asFloat64 &= isequal(Float64(op(X(a), X(b))), op(a, b))
        end
        asFloat64 &= (X(a) < X(b)) == (a < b) && (X(a) == X(b)) == (a == b) &&
                     isless(X(a), X(b)) == isless(a, b)
    end
    for a in special
        asFloat64 &= isequal(Float64(inv(X(a))), inv(a)) &&
                     isequal(Float64(abs(X(a))), abs(a)) &&
                     isequal(Float64(-X(a)), -a) &&
                     (a < 0 || 1 < a < Inf ||
                      isequal(Float64(sqrt(X(a))), sqrt(a))) &&
                     isnan(X(a)) == isnan(a) && isinf(X(a)) == isinf(a) &&
                     isfinite(X(a)) == isfinite(a) &&
                     signbit(X(a)) == signbit(a) && iszero(X(a)) == iszero(a)
        asFloat64 &= isequal(Float64(X(big(a))), a) &&
                     isequal(Float64(big(X(a))), a)
    end
    @test asFloat64
    @test_throws DomainError sqrt(X(-1))
    @test isequal(Float64(fma(X(Inf), X(2), X(1))), Inf) &&
          isequal(Float64(fma(X(1e200), X(1e200), X(0))), Inf)
    # A fused product and sum that cancel to the last bit are zero, which
    # their first words alone are not: the rounding of a one-word number's
    # square, as Kahan's determinant takes it, and through it the
    # determinant of a 2 × 2 block to its own rounding.
    ξ, a, c = X(1.1), X(0.7), X(1.7)
    @test iszero(fma(-ξ, ξ, ξ * ξ)) && fma(-1.1, 1.1, 1.1 * 1.1) != 0 &&
          within(Quadratics._determinant2(a, c, ξ),
                 big(a) * big(c) - big(ξ)^2; rtol = 8 * eps(X))
    @test words(X(Inf) + 1) == (Inf, 0.0) && words(1 / X(Inf)) == (0.0, 0.0)
    # Those results cost an elimination no memory: it divides every zero
    # below a pivot, and takes the root and the reciprocal of what it meets.
    function special!(out, x, y)
        for i in eachindex(out)
            out[i] = x[i] / y[i] + inv(y[i] / x[i]) + sqrt(x[i]) +
                     fma(x[i], y[i], x[i])
        end
        return out
    end
    none, some = zeros(X, 64), X.(1:64)
    special!(similar(none), none, some)
    @test (@allocated special!(similar(none), none, some)) <=
          2 * sizeof(none)
    # The conversions and functions that the package's generic code, and
    # LinearAlgebra's, ask of a real type, which the supplier lacks.
    @test ceil(Int, X(7) / 2) == 4 && round(Int, X(2.5)) == 2 &&
          trunc(Int, -X(7) / 2) == -3 && floor(Int, -X(7) / 2) == -4 &&
          trunc(BigInt, X(2)^100 + 0.5) == big(2)^100 &&
          Int(X(2)^62) == 2^62 && BigInt(X(2)^100 + 1) == big(2)^100 + 1
    @test_throws InexactError Int(X(1) / 3)
    # To `Integer` itself, an `Int` as for a Float64: Julia 1.10's Givens
    # rotations take their scaling's exponent this way, and the singular
    # values of a matrix of the type go through them (a test's `opnorm`).
    @test trunc(Integer, -X(7) / 2) === -3 &&
          floor(Integer, -X(7) / 2) === -4 &&
          ceil(Integer, X(7) / 2) === 4 && round(Integer, X(7) / 2) === 4
    # The fraction and the exponent, on the first word's scale, and through
    # them whether a number is a power of two (a test of the columns' basis
    # asks it of a scale).
    @test frexp(X(8)) == (0.5, 4) && frexp(-X(3) / 4) == (-0.75, 0) &&
          frexp(X(0)) == (0, 0) && isequal(frexp(X(Inf)), (X(Inf), 0)) &&
          ispow2(X(2)^-70) && !ispow2(X(8) + X(2)^-70) &&
          !ispow2(X(8) - X(2)^-70) && !ispow2(X(0))
    f, e = frexp(X(8) - X(2)^-70)
    @test ldexp(f, e) == X(8) - X(2)^-70 && e == 4 && f < 0.5
    M = X.(reshape(1:9, 3, 3)) ./ 7
    @test within(opnorm(M), opnorm(big.(M)); rtol = 64 * eps(X)) &&
          within(opnorm(M .+ im .* M'), opnorm(big.(M .+ im .* M'));
                 rtol = 64 * eps(X))
    @test X(1 // 3) == X(1) / 3 && X(π) == X(big(π)) && X(true) == 1 &&
          Float32(X(1) / 3) === 1.0f0 / 3 && X(2)^-3 == 0.125 &&
          X(-2)^X(3) == -8 && promote_type(X, BigFloat) === BigFloat &&
          promote_type(X, Float32) === X && widen(X) === BigFloat
    θ = X(7) / 10
    @test within(sin(θ), sin(big(θ)); rtol = 4 * eps(X)) &&
          within(atan(θ, -θ), atan(big(θ), -big(θ)); rtol = 4 * eps(X)) &&
          abs(abs(cis(θ)) - 1) <= 4 * eps(X) &&
          within(exp(log(θ)), θ; rtol = 8 * eps(X))
    @test eps(X) == 2.0^-104 && precision(X) == 105 &&
          nextfloat(X(1)) > 1 && prevfloat(X(1)) < 1 &&
          exponent(X(12)) == 3 && significand(X(12)) == 1.5 &&
          hash(X(3)) == hash(3.0) && isinteger(X(3)) && !isinteger(θ)
    # Equal and hashed by value, as Float64s are, whatever the sign of a
    # second word that is zero; whole numbers converted exactly; a number
    # beyond the range an infinity, and a scaling that leaves it too.
    @test isequal(-X(0.0), X(-0.0)) && hash(-X(0.0)) == hash(-0.0) &&
          !isequal(X(0.0), X(-0.0)) && isequal(X(NaN), X(NaN) + 1) &&
          !isequal(θ, X(0.7)) && hash(θ) != hash(X(0.7)) &&
          BigInt(X(2)^300 + 1) == big(2)^300 + 1 &&
          words(X(big"1e400")) === (Inf, 0.0) &&
          words(ldexp(X(1e300), 100)) === (Inf, 0.0) &&
          prevfloat(X(Inf)) == floatmax(Float64) &&
          words(round(X(-0.3))) === (-0.0, 0.0)
    v = randn(Xoshiro(1), X, 4)
    @test v isa Vector{X} && all(isfinite, v) && 0 <= rand(rng, X) < 1 &&
          randn(rng, Complex{X}) isa Complex{X}
    @test sprint(show, X(1) / 4) == "0.25" && sprint(show, X(-Inf)) == "-Inf"
end

@testset "a Float64 factor times columns in twice its precision" begin
    # By a kernel of its own, whose sums round once, at their end. Sums of
    # two words round at every step: they were off by a unit or two in what
    # a projection leaves of columns near its span, and by two to nine in
    # columns near its complement, which take many small corrections. No
    # test above this one shows that, so it runs in every tier.
    rng = Xoshiro(22)
    unit = big(2.0)^-106
    wide(M) = Twice64.(M) .+ Twice64(1e-17) .* randn(rng, size(M))
    off(got, exact, terms) = maximum(abs.(big.(got) .- exact) ./ terms) / unit
    A = randn(rng, 9, 5)
    for M in (A, view(A, 2:2:8, :), A')
        X, C = wide(randn(rng, size(M, 2), 3)), wide(randn(rng, size(M, 1), 3))
        for (α, β) in ((1, 0), (1, 1), (-1, 1), (-0.5, 0.25))
            exact = α .* (big.(M) * big.(X)) .+ β .* big.(C)
            terms = abs.(M) * abs.(X) .+ abs.(C)
            into = iszero(β) ? fill(Twice64(NaN), size(C)) : copy(C)
            got = multiply!(JuliaBackend(), into, M, X, α, β)
            @test got === into
            @test off(got, exact, terms) <= 1
        end
    end
    for (n, k) in ((11, 10), (200, 24)), t in (1e-8, 1e-16)
        V, W = Matrix(qr(randn(rng, n, k)).Q), wide(randn(rng, n, 10))
        within, beside = V * wide(randn(rng, k, 10)), W .- V * (V' * W)
        for (X, limit) in ((within .+ t .* W, 1e-6), (beside .+ t .* within, 1))
            onto = zeros(Twice64, k, 10)
            multiply!(JuliaBackend(), onto, V', X, 1, 0)
            exact = big.(X) .- big.(V) * big.(onto)
            terms = abs.(V) * abs.(onto) .+ abs.(X)
            left = multiply!(JuliaBackend(), copy(X), V, onto, -1, 1)
            @test off(left, exact, terms) <= limit
        end
    end
    # A product of 2²⁰ terms or more takes its rows in pieces, on the
    # threads there are: a row's sum is the same bits whichever piece it is
    # in, so those of a few rows taken alone are those rows of the whole.
    M, X = randn(rng, 4100, 32), wide(randn(rng, 32, 8))
    C = wide(randn(rng, 4100, 8))
    @test length(M) * size(X, 2) >= Quadratics._TWICE_TERMS
    whole = multiply!(JuliaBackend(), copy(C), M, X, 1, 1)
    for rows in (1:3, 1020:1030, 3075:4100)
        @test multiply!(JuliaBackend(), C[rows, :], M[rows, :], X, 1, 1) ==
              whole[rows, :]
    end
    @test_throws DimensionMismatch multiply!(
        JuliaBackend(), zeros(Twice64, 9, 2), A, zeros(Twice64, 4, 2), 1, 0)
end

DEBUGGING &&
@testset "a stored factor's adjoint times columns in twice its precision" begin
    # The adjoint of a factor that is stored by its columns is taken from
    # the factor as it is, a block of its rows at a time
    # (`_addTwiceAdjoint!`, developer notes §9): the bits are those of the
    # adjoint laid out whole, for a view of the factor's rows and of the
    # columns' too, with the rows in one block or in several, and for a
    # factor without columns.
    rng = Xoshiro(23)
    wide(M) = Twice64.(M) .+ Twice64(1e-17) .* randn(rng, size(M))
    words(M) = Quadratics._words.(M)
    for (n, p) in ((5, 3), (700, 6), (3000, 48), (40, 0))
        U, X = randn(rng, n + 7, p), wide(randn(rng, n + 9, 4))
        C, rows = wide(randn(rng, p, 4)), 4:n+3
        @test n > 40 ? n * p > Quadratics._ADJOINT_ENTRIES :
                       n * p <= Quadratics._ADJOINT_ENTRIES
        for (α, β) in ((1, 1), (-0.5, 0))
            laidOut = multiply!(JuliaBackend(), copy(C),
                                Matrix(view(U, rows, :)'), X[rows .+ 2, :],
                                α, β)
            for (factor, columns) in (
                    (view(U, rows, :)', view(X, rows .+ 2, :)),
                    (transpose(U[rows, :]), X[rows .+ 2, :]))
                @test words(multiply!(JuliaBackend(), copy(C), factor,
                                      columns, α, β)) == words(laidOut)
            end
        end
    end
    # A view of a factor's rows, and of the columns', is read as it is
    # stored as well: the bits of the product with their copies, into a
    # view of the rows written, as a group's product takes them.
    U, X = randn(rng, 30, 5), wide(randn(rng, 9, 3))
    out = wide(randn(rng, 20, 3))
    for (α, β) in ((1, 1), (-1, 1), (-0.5, 0.25))
        copied = multiply!(JuliaBackend(), out[5:16, :], U[4:15, :],
                           X[3:7, :], α, β)
        into = copy(out)
        multiply!(JuliaBackend(), view(into, 5:16, :), view(U, 4:15, :),
                  view(X, 3:7, :), α, β)
        @test words(into[5:16, :]) == words(copied)
        @test words(into[[1:4; 17:20], :]) == words(out[[1:4; 17:20], :])
    end
end

DEBUGGING &&
@testset "a Gram matrix of columns in twice the precision" begin
    # VᴴX for V and X both in twice the working precision is the sums of V's
    # two words with X, in the same three words and rounded once
    # (`_addTwiceAdjoint!`, developer notes §9, "A Gram matrix in twice the
    # precision"): within a unit of 2⁻¹⁰⁶ of |V|ᵀ|X|, for columns whose
    # terms cancel in it (what a projection leaves beside V's span), for
    # views of the rows, with α and β, with the rows in one block or in
    # several, and into an array that is V's own; for complex columns by
    # their real and imaginary parts, within √2 units. An adjoint that the
    # sums do not take goes by the backend's loops.
    rng = Xoshiro(24)
    unit = big(2.0)^-106
    wide(M) = Twice64.(M) .+ Twice64(1e-17) .* randn(rng, size(M))
    off(got, exact, terms) = maximum(abs.(big.(got) .- exact) ./ terms) / unit
    for (n, K) in ((21, 14), (81, 12), (700, 6), (3000, 2))
        V, X = wide(randn(rng, n + 3, K)), wide(randn(rng, n + 3, K + 1))
        X .-= V * (Twice64.(Float64.(V' * X)) ./ Twice64(n))
        C = wide(randn(rng, K, K + 1))
        @test (n > 100) == (n * K > Quadratics._ADJOINT_ENTRIES)
        for (rowsV, rowsX) in ((1:n+3, 1:n+3), (2:n+1, 3:n+2)),
            (α, β) in ((1, 0), (-0.5, 0.25))
            Vr, Xr = view(V, rowsV, :), view(X, rowsX, :)
            exact = α .* (big.(Vr)' * big.(Xr)) .+ β .* big.(C)
            terms = abs.(big.(Vr))' * abs.(big.(Xr)) .+ abs.(big.(C))
            into = iszero(β) ? fill(Twice64(NaN), size(C)) : copy(C)
            got = multiply!(JuliaBackend(), into, Vr', Xr, α, β)
            @test got === into
            @test off(got, exact, terms) <= 1
            @test multiply!(JuliaBackend(), copy(C), transpose(Matrix(Vr)),
                            Matrix(Xr), α, β) == got
        end
        @test multiply(V', X) == multiply!(JuliaBackend(), copy(C), V', X,
                                           1, 0)
    end
    # Complex columns: each part of the product is two products of real
    # parts in the same three words, for the adjoint and for the transpose.
    wideComplex(n, k) =
        complex.(wide(randn(rng, n, k)), wide(randn(rng, n, k)))
    for (n, K) in ((21, 14), (700, 6)), op in (adjoint, transpose)
        V, X = wideComplex(n, K), wideComplex(n, K + 1)
        C = wideComplex(K, K + 1)
        for (α, β) in ((1, 0), (-0.5, 0.25))
            exact = α .* (op(big.(V)) * big.(X)) .+ β .* big.(C)
            terms = abs.(big.(V))' * abs.(big.(X)) .+ abs.(big.(C))
            into = iszero(β) ? fill(Complex{Twice64}(NaN), size(C)) : copy(C)
            got = multiply!(JuliaBackend(), into, op(V), X, α, β)
            @test got === into
            @test off(got, exact, terms) <= 1.5
            @test multiply!(JuliaBackend(), copy(C), op(view(V, 1:n, :)),
                            view(X, 1:n, :), α, β) == got
        end
    end
    # Into V's own array, which is read before it is written.
    V, X = wide(randn(rng, 5, 5)), wide(randn(rng, 5, 5))
    apart = multiply!(JuliaBackend(), zeros(Twice64, 5, 5), V', X, 1, 0)
    @test multiply!(JuliaBackend(), V, copy(V)', X, 1, 0) == apart
    V = wide(randn(rng, 5, 5))
    apart = multiply!(JuliaBackend(), zeros(Twice64, 5, 5), V', X, 1, 0)
    @test multiply!(JuliaBackend(), V, V', X, 1, 0) == apart
    # More rows of the adjoint than the sums take in one piece: the loops.
    p = Quadratics._TWICE_ROWS + 1
    V, X = wide(randn(rng, 2, p)), wide(randn(rng, 2, 1))
    @test multiply!(JuliaBackend(), zeros(Twice64, p, 1), V', X, 1, 0) ==
          multiply!(JuliaBackend(), zeros(Twice64, p, 1), Matrix(V'), X, 1, 0)
    @test_throws DimensionMismatch multiply!(
        JuliaBackend(), zeros(Twice64, 5, 2), V', zeros(Twice64, 3, 2), 1, 0)
end

@testset "a largest eigenvalue as a proven bound" begin
    # Past the order `_PROVEN_ORDER` a Gram matrix's norm is a bound on its
    # largest eigenvalue that a factorization proves, at most 64 p ε above
    # Lanczos' value (developer notes §9, "The scale of a long chain"): on a
    # band and on a matrix without one, real and complex, against LAPACK's
    # eigenvalue. At that order and below it is the largest of the
    # eigenvalues, as before, and so it is where no bound is proven. No
    # test above this one reaches that order, so it runs in every tier.
    rng = Xoshiro(23)
    function banded(p, b, T)
        B = zeros(T, p + b, p)
        for j in 1:p
            B[j:j+b, j] .= randn(rng, T, b + 1)
        end
        return B' * B
    end
    p = Quadratics._PROVEN_ORDER + 40
    for T in (Float64, ComplexF64), b in (5, p - 1)
        G = banded(p, b, T)
        λ = eigmax(Hermitian(G))
        μ = Quadratics._gramNorm²(G)
        @test Quadratics._halfBand(G) == b
        @test μ == Quadratics._provenLargest(G)
        @test λ * (1 - p * eps()) <= μ <= λ * (1 + 65 * p * eps())
        @test Quadratics._definiteOnBand(G, b, μ)
        @test !Quadratics._definiteOnBand(G, b, λ * (1 - 1e-9))
    end
    small = banded(Quadratics._PROVEN_ORDER, 5, Float64)
    @test Quadratics._gramNorm²(small) == last(hermitianEigenvalues(small))
    @test Quadratics._provenLargest(zeros(p, p)) === nothing
    @test Quadratics._gramNorm²(zeros(p, p)) == 0
    α, β = randn(rng, 12), randn(rng, 11)
    @test Quadratics._tridiagonalLargest(α, β) ≈
          eigmax(SymTridiagonal(α, β)) rtol = 8 * eps()
    # In every precision, on blocks [2 1; 1 3] of weights under one but for
    # the first, of weight 100: the largest eigenvalue is 50(5 + √5).
    weights = [100; 0.5 .+ rand(rng, p ÷ 2 - 1) ./ 2]
    for T in (Float64, Twice64, BigFloat)
        G = zeros(T, p, p)
        for (k, weight) in enumerate(weights)
            G[2k-1:2k, 2k-1:2k] .= T(weight) .* [2 1; 1 3]
        end
        λ = T(50 * (5 + sqrt(big(5))))
        μ = Quadratics._gramNorm²(G)
        @test μ == Quadratics._provenLargest(G)
        @test λ * (1 - p * eps(T)) <= μ <= λ * (1 + 65 * p * eps(T))
    end
end

DEBUGGING &&
@testset "solvers: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(21)
    n = 6
    tol = tolerance(T)
    M = rnd(rng, T, n, n)
    H = randomHermitianPD(rng, T, n)
    b, B = rnd(rng, T, n), rnd(rng, T, n, 3)

    @test norm(M * solveLU(backend, M, b) - b) <=
          tol * norm(M) * norm(solveLU(backend, M, b))
    # An adjoint is its conjugate transpose, not the data as stored.
    @test norm(M' * solveLU(backend, M', b) - b) <=
          tol * norm(M) * norm(solveLU(backend, M', b))
    X = solveLU(backend, M, B)
    @test size(X) == size(B) && norm(M * X - B) <= tol * norm(M) * norm(X)
    @test_throws SingularException solveLU(backend, T[1 2; 2 4], T[1, 1])
    # So is a solution that overflows, on every backend (BigFloat's range
    # holds this one).
    real(T) === BigFloat ||
        @test_throws SingularException solveLU(backend, T[1e-300 0; 0 1],
                                               T[1e300, 1])
    # A kept factorization solves as often as asked, bit for bit as the
    # one-shot does; a singular matrix throws at its solves, not before.
    F = factorLU(backend, M)
    @test F isa LUFactorization{T}
    @test isequal(solveLU(F, B), X) && isequal(solveLU(F, B), X) &&
          isequal(solveLU(F, b), solveLU(backend, M, b))
    @test_throws SingularException solveLU(factorLU(backend, T[1 2; 2 4]),
                                           T[1, 1])
    # The zero pivot decides, whatever the right-hand side: an empty one
    # throws on every backend too (faer's returned before it factored), and
    # every backend reports the step of the zero pivot.
    @test factorLU(backend, T[1 2; 2 4]).info == 2
    @test_throws SingularException solveLU(backend, T[1 2; 2 4],
                                           zeros(T, 2, 0))
    @test_throws SingularException solveLU(factorLU(backend, T[1 2; 2 4]),
                                           zeros(T, 2, 0))
    @test size(solveLU(backend, M, zeros(T, n, 0))) == (n, 0)
    @test_throws DimensionMismatch solveLU(F, rnd(rng, T, n + 1))
    T <: Real && @test_throws ArgumentError solveLU(F, complex.(b))

    X = choleskySolve(backend, H, B)
    @test norm(H * X - B) <= tol * norm(H) * norm(X)
    @test choleskySolve(backend, H', B) ≈ X rtol = tol
    # Only the lower triangle is read.
    garbage = copy(H)
    for j in 2:n, i in 1:j-1
        garbage[i, j] = T(NaN)
    end
    @test choleskySolve(backend, garbage, B) ≈ X rtol = tol
    @test isPositiveDefinite(backend, H)
    @test !isPositiveDefinite(backend, -H)
    @test_throws PosDefException choleskySolve(backend, -H, B)

    # A triangular solve reads one triangle of its matrix, as it is or as
    # its adjoint, with its diagonal or with ones in its place: each of the
    # eight against the triangle multiplied back, with NaN wherever it is
    # not to read.
    A = rnd(rng, T, n, n) ./ n + 2I
    for upper in (false, true), adjoint in (false, true), unit in (false, true)
        marked = copy(A)
        for j in 1:n, i in 1:n
            (upper ? i > j : i < j) && (marked[i, j] = T(NaN))
            unit && i == j && (marked[i, j] = T(NaN))
        end
        triangle = upper ? triu(A) : tril(A)
        unit && (triangle[diagind(triangle)] .= one(T))
        adjoint && (triangle = Matrix(triangle'))
        X = solveTriangular(backend, marked, B; upper, adjoint, unit)
        @test X isa Matrix{T} && size(X) == size(B)
        @test norm(triangle * X - B) <= tol * norm(triangle) * norm(X)
        # A vector is solved as a column is, to rounding: faer and BLAS
        # take the columns of a right-hand side together.
        x = solveTriangular(backend, marked, B[:, 1]; upper, adjoint, unit)
        @test x isa Vector{T}
        @test x ≈ X[:, 1] rtol = tol
    end
    # The adjoint as a wrapper is the same solve: A' has A's lower triangle,
    # conjugated, as its upper one.
    @test solveTriangular(backend, A', B; upper = true) ≈
          solveTriangular(backend, A, B; adjoint = true) rtol = tol
    # A leading block of a larger array, as the columns' basis hands its
    # factor over (and rows and columns two apart): the block's own solve,
    # and nothing written to the arguments.
    wide, kept = rnd(rng, T, 2n, 2n) ./ n + 2I, copy(B)
    held = copy(wide)
    @test isequal(solveTriangular(backend, view(wide, 1:n, 1:n), B),
                  solveTriangular(backend, wide[1:n, 1:n], B))
    @test solveTriangular(backend, view(wide, 1:2:2n, 1:2:2n), B;
                          upper = true) ≈
          solveTriangular(backend, wide[1:2:2n, 1:2:2n], B; upper = true) rtol =
              tol
    @test isequal(wide, held) && isequal(B, kept)
    # An exactly zero entry of the diagonal throws, with its place, unless
    # ones stand in the diagonal's place; a solution that overflows comes
    # back as it is.
    singular = copy(A)
    singular[4, 4] = 0
    @test_throws SingularException(4) solveTriangular(backend, singular, B)
    @test all(isfinite, solveTriangular(backend, singular, B; unit = true))
    real(T) === BigFloat ||
        @test !isfinite(solveTriangular(backend, T[1e-30 0; 0 1],
                                        T[floatmax(real(T)), 1])[1])
    @test size(solveTriangular(backend, A, zeros(T, n, 0))) == (n, 0)
    @test size(solveTriangular(backend, zeros(T, 0, 0),
                               zeros(T, 0, 2))) == (0, 2)
    @test_throws DimensionMismatch solveTriangular(backend, A,
                                                   rnd(rng, T, n + 1))
    @test_throws DimensionMismatch solveTriangular(backend, A[:, 1:n-1], b)
    # The inverse of a unit lower triangle, which the certificate of a
    # count takes: unit lower triangular itself, exactly.
    for order in (1, 2, n, 40)
        L = Matrix(UnitLowerTriangular(rnd(rng, T, order, order) ./ order))
        X = Quadratics._unitLowerInverse(backend, L)
        @test X isa Matrix{T} && all(isone, diag(X)) &&
              all(iszero, triu(X, 1))
        @test norm(L * X - I) <= tol * norm(X)
        backend == linearAlgebraBackend(L) &&
            @test isequal(Quadratics._unitLowerInverse(L), X)
    end
end

DEBUGGING &&
@testset "Hermitian eigendecomposition: \
          $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(22)
    n = 7
    tol = tolerance(T)
    M = rnd(rng, T, n, n)
    H = (M + M') / 2                                         # indefinite
    @test hermitianPart(M) == H && hermitianPart(M) isa Matrix{T}
    # The numerical range of a Gram matrix and the pencil on it: columns of
    # lengths far apart, one of them the sum of two others.
    X = rnd(rng, T, 2n, 4) .* real(T)[1 1e-3 1e3 1]
    X = hcat(X, X[:, 1] .+ X[:, 2])
    gram = hermitianPart(X' * X)
    scale, B = gramRange(gram; tolerance = sqrt(tol))
    Q = (X .* transpose(scale)) * B
    @test size(B) == (5, 4) && norm(Q' * Q - I) <= 1e2 * tol
    A = Diagonal(real(T).(1:2n))
    θ, C, dropped = hermitianPencil(hermitianPart(X' * A * X), gram;
                                    tolerance = sqrt(tol))
    @test dropped == 1 && issorted(θ) && θ isa Vector{real(T)}
    @test norm(C' * gram * C - I) <= 1e2 * tol
    @test norm((X * C)' * A * (X * C) - Diagonal(θ)) <= 1e2 * tol * 2n
    @test_throws ArgumentError hermitianPencil(fill(T(NaN), 5, 5), gram;
                                               tolerance = sqrt(tol))
    values, V = hermitianEigen(backend, H)
    @test values isa Vector{real(T)}
    @test issorted(values)
    @test norm(H * V - V * Diagonal(values)) <= tol * norm(H)
    @test norm(V' * V - I) <= tol
    valuesᴴ, Vᴴ = hermitianEigen(backend, H')        # H' == H
    @test norm(H * Vᴴ - Vᴴ * Diagonal(valuesᴴ)) <= tol * norm(H)
    # The minimum eigenpair, as at the PSD wall.
    @test within(real(dot(V[:, 1], H * V[:, 1])),
                 values[1]) atol = tol * norm(H)
    # Only the lower triangle is read.
    garbage = copy(H)
    garbage[1, end] = T(NaN)
    @test hermitianEigen(backend, garbage)[1] ≈ values rtol = tol
    # The eigenvalues alone: the decomposition's to rounding, in the Julia
    # pipeline bit for bit, and from the lower triangle too.
    eigenvalues = hermitianEigenvalues(backend, H)
    @test eigenvalues isa Vector{real(T)} && issorted(eigenvalues)
    @test eigenvalues ≈ values rtol = tol
    backend isa JuliaBackend && @test eigenvalues == values
    @test hermitianEigenvalues(backend, garbage) ≈ values rtol = tol
    # With the sweeps' rotations recorded, whose product is the eigenvectors
    # to the bit: for a caller that needs the vectors of some of its
    # matrices only (the wall's span).
    if backend isa JuliaBackend
        recorded, rotations = Quadratics._recordedEigenvalues(H)
        @test recorded == values
        @test Quadratics._accumulatedVectors(rotations) == V
    end
    # Diagonals whose product overflows still rotate (the Jacobi reference
    # had skipped every pair).
    huge, off = floatmax(real(T)) / 4, real(T)(0.1)
    values₂ = hermitianEigen(backend, huge .* T[1 off; off 1])[1]
    @test values₂ ≈ huge .* [1 - off, 1 + off] rtol = tol
end

DEBUGGING &&
@testset "singular values: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(29)
    tol = tolerance(T)
    # A = UΣVᴴ with orthonormal columns and the values in order, on square,
    # tall and wide matrices of full rank and short of it; the values alone;
    # and the values against the roots of AᴴA's eigenvalues in BigFloat.
    for (m, n) in ((1, 1), (6, 6), (9, 4), (4, 9), (5, 1), (1, 5)),
        rank in unique((min(m, n), max(1, min(m, n) - 2)))
        A = rnd(rng, T, m, rank) * rnd(rng, T, rank, n)
        k = min(m, n)
        U, σ, V = singularDecomposition(backend, A)
        @test U isa Matrix{T} && V isa Matrix{T} && σ isa Vector{real(T)}
        @test size(U) == (m, k) && size(V) == (n, k) && length(σ) == k
        @test issorted(σ; rev = true) && all(>=(0), σ)
        @test norm(U * Diagonal(σ) * V' - A) <= tol * norm(A)
        @test norm(U' * U - I) <= tol && norm(V' * V - I) <= tol
        alone = singularValues(backend, A)
        @test alone isa Vector{real(T)} && norm(alone - σ) <= tol * σ[1]
        backend isa JuliaBackend && @test isequal(alone, σ)
        # (a reference for the types below its own precision: the Gram
        # matrix's eigenvalues are the squares, to its rounding)
        real(T) === BigFloat && continue
        wide = Complex{BigFloat}.(A)
        squares = reverse(hermitianEigenvalues(JuliaBackend(),
                                               wide' * wide))[1:k]
        @test norm(big.(σ) .- sqrt.(max.(squares, 0))) <= tol * σ[1]
    end
    # An adjoint is its conjugate transpose, and a block of a larger array
    # is the block's own.
    A = rnd(rng, T, 7, 4)
    U, σ, V = singularDecomposition(backend, A')
    @test norm(U * Diagonal(σ) * V' - A') <= tol * norm(A)
    @test singularValues(backend, A') ≈ singularValues(backend, A) rtol = tol
    held = rnd(rng, T, 9, 9)
    @test isequal(singularDecomposition(backend, view(held, 2:8, 3:6)),
                  singularDecomposition(backend, held[2:8, 3:6]))
    # Nothing to decompose, and a matrix of zeros: orthonormal vectors all
    # the same.
    U, σ, V = singularDecomposition(backend, zeros(T, 0, 3))
    @test size(U) == (0, 0) && isempty(σ) && size(V) == (3, 0)
    @test isempty(singularValues(backend, zeros(T, 3, 0)))
    U, σ, V = singularDecomposition(backend, zeros(T, 5, 3))
    @test all(iszero, σ) && norm(U' * U - I) <= tol && norm(V' * V - I) <= tol
    # Forms as those of the tight constraints of a dual solve's lock-in,
    # with singular values of about 1/4 and of about 10⁻¹², on some of which
    # LAPACK's divide and conquer does not converge: its backend falls to
    # its QR iteration, whose vectors are 10⁻¹¹ off orthonormal; faer's and
    # the reference's are to rounding.
    if T === Float64
        d = [0.2, 0.3, 0.2, 0.2, 0.3, 0.2, 0.2, 0.2, 0.2, 2e-4, 0.03, 0.2,
             0.3, 9e-10, 8e-12, 1e-11, 7e-12, 6e-12, 3e-12, 8e-13, 3e-12,
             5e-12, 5e-12, 7e-12, 7e-12, 2e-21]
        e = [0.003, 0.04, 0.01, 0.01, 0.05, 0.01, 0.004, 0.002, 0.1, 0.2,
             2e-5, 2e-7, 7e-5, 6e-12, 8e-12, 9e-13, 3e-13, 2e-12, 5e-12,
             6e-12, 2e-12, 2e-12, 1e-13, 1e-14, 7e-17]
        near(x) = x .* (1 .+ 0.05 .* randn(rng, length(x)))
        orthonormal = backend isa LapackBackend ? 1e-9 : tol
        for copy in 1:(backend isa JuliaBackend ? 4 : 40)
            A = copy == 1 ? Matrix(Bidiagonal(d, e, :U)) :
                            Matrix(Bidiagonal(near(d), near(e), :U))
            U, σ, V = singularDecomposition(backend, A)
            @test norm(U * Diagonal(σ) * V' - A) <= 100 * eps()
            @test issorted(σ; rev = true) &&
                  norm(U' * U - I) + norm(V' * V - I) <= orthonormal
        end
    end
end

DEBUGGING &&
@testset "the Cholesky factor and the QR factorization: \
          $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(31)
    tol = tolerance(T)
    # A = LLᴴ from the lower triangle alone, L lower triangular with a
    # real positive diagonal; the upper factor is its adjoint; a matrix
    # that is not positive definite is told, and nothing is thrown.
    for n in (1, 2, 5, 12)
        G = rnd(rng, T, n + 3, n)
        A = G' * G
        L, definite = factorCholesky(backend, A)
        @test definite && L isa Matrix{T} && istril(L)
        @test all(>(0), real.(diag(L))) && all(iszero, imag.(diag(L)))
        @test norm(L * L' - A) <= tol * norm(A)
        U, alsoDefinite = factorCholesky(backend, A; upper = true)
        @test alsoDefinite && U == L'
        garbage = copy(A)
        n > 1 && (garbage[1, end] = T(NaN))
        @test isequal(factorCholesky(backend, garbage)[1], L)
        held = rnd(rng, T, n + 2, n + 2)
        view(held, 2:n+1, 2:n+1) .= A
        @test isequal(factorCholesky(backend, view(held, 2:n+1, 2:n+1))[1], L)
        indefinite = copy(A)
        indefinite[end, end] = -abs(indefinite[end, end])
        @test !factorCholesky(backend, indefinite)[2]
        @test !factorCholesky(backend, zeros(T, n, n))[2]
        notFinite = copy(A)
        notFinite[end, end] = T(NaN)
        @test !factorCholesky(backend, notFinite)[2]
    end
    L, definite = factorCholesky(backend, zeros(T, 0, 0))
    @test size(L) == (0, 0) && definite
    @test_throws DimensionMismatch factorCholesky(backend, zeros(T, 2, 3))
    # A = QR with orthonormal columns and R upper trapezoidal, its diagonal
    # real and not negative, thin and whole; R against the reference's in
    # BigFloat, the factors of independent columns being one pair.
    for (m, n) in ((1, 1), (6, 6), (9, 4), (4, 9), (5, 1), (1, 5)),
        full in (false, true)
        A = rnd(rng, T, m, n)
        k, columns = min(m, n), full ? m : min(m, n)
        Q, R = columnQR(backend, A; full)
        @test Q isa Matrix{T} && R isa Matrix{T}
        @test size(Q) == (m, columns) && size(R) == (columns, n)
        @test istriu(R) && all(>=(0), real.(diag(R))) &&
              all(iszero, imag.(diag(R)))
        @test norm(Q * R - A) <= tol * norm(A)
        @test norm(Q' * Q - I) <= tol
        real(T) === BigFloat && continue
        wide = columnQR(JuliaBackend(), Complex{BigFloat}.(A); full)[2]
        @test norm(Complex{BigFloat}.(R) .- wide) <= tol * norm(A)
    end
    # The columns of the whole factor past the matrix's own are a basis of
    # their complement; a block of a larger array is the block's own;
    # nothing to factor, and columns of zeros.
    A = rnd(rng, T, 9, 3)
    Q, R = columnQR(backend, A; full = true)
    @test norm(Q[:, 4:end]' * A) <= tol * norm(A)
    @test all(iszero, R[4:end, :])
    held = rnd(rng, T, 9, 9)
    @test isequal(columnQR(backend, view(held, 2:8, 3:6)),
                  columnQR(backend, held[2:8, 3:6]))
    Q, R = columnQR(backend, zeros(T, 4, 0); full = true)
    @test Q == I && size(Q) == (4, 4) && size(R) == (4, 0)
    Q, R = columnQR(backend, zeros(T, 4, 0))
    @test size(Q) == (4, 0) && size(R) == (0, 0)
    Q, R = columnQR(backend, zeros(T, 5, 2))
    @test all(iszero, R) && norm(Q' * Q - I) <= tol
end

DEBUGGING &&
@testset "Hermitian inertia: $(nameof(typeof(backend))), $T" for (backend, T) in
         hostCases((MACHINE_TYPES..., DOUBLE_TYPES..., BigFloat,
                    Complex{BigFloat}))
    rng = Xoshiro(26)
    @test hermitianInertia(backend, zeros(T, 0, 0)) == (0, 0, 0)
    # Q diag(λ) Qᴴ with known signs, eigenvalues spread over four orders.
    for n in (1, 2, 5, 12), trial in 1:4
        λ = rand(rng, (-1, 1), n) .* 10.0 .^ (4 .* rand(rng, n) .- 2)
        Q = Matrix(qr(randn(rng, T <: Complex ? ComplexF64 : Float64, n, n)).Q)
        H = T.(Q * Diagonal(λ) * Q')
        H = (H + H') / 2
        @test hermitianInertia(backend, H) ==
              (count(>(0), λ), count(<(0), λ), 0)
        garbage = copy(H)  # only the lower triangle is read
        n > 1 && (garbage[1, end] = T(NaN))
        @test hermitianInertia(backend, garbage) == hermitianInertia(backend, H)
    end
    # Zero diagonals force 2 × 2 pivots; exact zeros count as zero eigenvalues.
    @test hermitianInertia(backend, T[0 1; 1 0]) == (1, 1, 0)
    @test hermitianInertia(backend, T[0 1 0; 1 0 0; 0 0 0]) == (1, 1, 1)
    @test hermitianInertia(backend, zeros(T, 3, 3)) == (0, 0, 3)
    @test hermitianInertia(backend, T[1e-8 1; 1 2e-8]) == (1, 1, 0)
    # An arrowhead, like the bordered systems of the direct methods: diagonal
    # entries of both signs, tiny next to the dense border but resolvable
    # (their eigenvalues, interlaced with them, are far above ε‖B‖).
    m = 30
    δ = rand(rng, (-1, 1), m) .* 1e4 .* eps(real(T)) .* (1 .+ rand(rng, m))
    u = rnd(rng, T, m)
    B = zeros(T, m + 1, m + 1)
    B[1:m, 1:m] .= Diagonal(δ)
    B[1:m, end] .= u
    B[end, 1:m] .= conj.(u)
    B[end, end] = -1
    expected = count(<(0), hermitianEigen(JuliaBackend(), big.(B))[1])
    @test hermitianInertia(backend, B)[2] == expected
end

DEBUGGING &&
@testset "the reference's Bunch–Kaufman keeps its Schur complements \
          Hermitian" begin
    # A zero diagonal makes about every third pivot 2 × 2, whose update
    # drifted the two triangles apart when each was updated on its own
    # (developer notes §8): the blocks were off by 2.2 × 10² to 3.4 × 10²ε
    # in Float64 and 2.6 × 10³ to 6.4 × 10³ε in ComplexF64 against the same
    # elimination in BigFloat, and are within 80ε now on Julia 1.13; on
    # 1.10, whose random matrices differ, one in ComplexF64 is off by
    # 2.0 × 10²ε. Each type's bound lies between the two.
    for (T, bound) in ((Float64, 150), (ComplexF64, 1000)), trial in 1:2
        rng = Xoshiro(28 + trial)
        M = randn(rng, T, 150, 150)
        H = M + M'
        H[diagind(H)] .= 0
        d, s = Quadratics._bunchKaufmanBlocks(H)
        dBig, sBig = Quadratics._bunchKaufmanBlocks(big.(H))
        @test findall(!iszero, s) == findall(!iszero, sBig)
        @test max(maximum(abs, d - dBig), maximum(abs, s - sBig)) <=
              bound * eps() * max(maximum(abs, dBig), maximum(abs, sBig))
        @test hermitianInertia(JuliaBackend(), H) ==
              hermitianInertia(LapackBackend(), H)
    end
end

DEBUGGING &&
@testset "the reference's Bunch–Kaufman takes separate blocks one by one: \
          $T" for T in (Float64, ComplexF64, Twice64, BigFloat)
    # A step works on the rows that its pivot reaches (developer notes §8),
    # so a matrix of separate blocks is eliminated block by block: its d and
    # s are the blocks' own, bit for bit, and its inertia their sum. (The
    # blocks of even order are hollow, which takes 2 × 2 pivots.)
    rng = Xoshiro(30)
    blocks = map((1, 2, 5, 8, 3, 6)) do n
        H = rnd(rng, T, n, n)
        H = H + H'
        iseven(n) && (H[diagind(H)] .= 0)
        H
    end
    whole = Matrix(cat(blocks...; dims = (1, 2)))
    d, s = Quadratics._bunchKaufmanBlocks(whole)
    parts = map(Quadratics._bunchKaufmanBlocks, blocks)
    @test d == reduce(vcat, first.(parts))
    @test s == reduce(vcat, last.(parts))
    @test any(!iszero, s)
    @test hermitianInertia(JuliaBackend(), whole) ==
          reduce(.+, hermitianInertia.(Ref(JuliaBackend()), blocks))
    # With the blocks' rows interleaved the factors reproduce the matrix,
    # PAPᵀ = LBLᴴ, and count as before.
    p = randperm(rng, size(whole, 1))
    mixed = whole[p, p]
    F = Quadratics._factorLBLt(JuliaBackend(), mixed)
    below = F.s[1:end-1]
    B = diagm(0 => T.(F.d), -1 => below, 1 => conj.(below))
    @test F.L * B * F.L' ≈ mixed[F.p, F.p] rtol = tolerance(T)
    @test F.inertia == hermitianInertia(JuliaBackend(), whole)
end

DEBUGGING &&
@testset "Hermitian inertia on every backend: $(B.name), $T" for B in BACKENDS,
                                                               T in B.eltypes
    # A device's inertia is counted on the host (its matrices are small),
    # from the lower triangle as there.
    rng = Xoshiro(27)
    λ = [-2.0, -0.5, 1e-3, 1.0, 3.0, 7.0]
    Q = Matrix(qr(randn(rng, T <: Complex ? ComplexF64 : Float64, 6, 6)).Q)
    H = T.(Q * Diagonal(λ) * Q')
    H = (H + H') / 2
    @test hermitianInertia(B.to(H)) == (4, 2, 0)
    @test hermitianInertia(B.to(T[0 1 0; 1 0 0; 0 0 0])) == (1, 1, 1)
    @test hermitianInertia(B.to(zeros(T, 0, 0))) == (0, 0, 0)
end

@testset "faer, LAPACK and Julia agree" begin
    rng = Xoshiro(23)
    for T in MACHINE_TYPES, backend in CPU_BACKENDS
        tol = tolerance(T)
        H = randomHermitianPD(rng, T, 8)
        B = rnd(rng, T, 8, 2)
        @test hermitianEigen(backend, H)[1] ≈
              hermitianEigen(JuliaBackend(), H)[1] rtol = tol
        @test hermitianEigenvalues(backend, H) ≈
              hermitianEigenvalues(JuliaBackend(), H) rtol = tol
        @test choleskySolve(backend, H, B) ≈
              choleskySolve(JuliaBackend(), H, B) rtol = tol
        # (a Cholesky factor, and the R of independent columns with its
        # diagonal positive, are one matrix whichever backend made them)
        L, definite = factorCholesky(backend, H)
        @test definite
        @test L ≈ factorCholesky(JuliaBackend(), H)[1] rtol = tol
        @test !factorCholesky(backend, -H)[2]
        Q, R = columnQR(backend, B)
        @test norm(Q * R - B) <= tol * norm(B) && norm(Q' * Q - I) <= tol
        @test R ≈ columnQR(JuliaBackend(), B)[2] rtol = tol
        @test solveLU(backend, H, B) ≈ solveLU(JuliaBackend(), H, B) rtol = tol
    end
end

@testset "the inertia's factors and their certificate" begin
    # The LBLᴴ factors on every CPU backend, PAPᵀ = LBLᴴ with the inertia
    # hermitianInertia counts, and the certificate that this inertia is A's
    # (developer notes §6, "Certified counts"): it holds far from
    # singularity.
    rng = Xoshiro(29)
    for T in MACHINE_TYPES, backend in (CPU_BACKENDS..., JuliaBackend())
        H = rnd(rng, T, 12, 12)
        H = H + H'
        F = Quadratics._factorLBLt(backend, H)
        s = F.s[1:end-1]
        B = diagm(0 => T.(F.d), -1 => s, 1 => conj.(s))
        @test F.L * B * F.L' ≈ H[F.p, F.p] rtol = tolerance(T)
        @test istril(F.L) && all(isone, diag(F.L))
        @test F.inertia == hermitianInertia(backend, H)
        @test Quadratics._inertiaCertificate(H, F; inverse = true) <= 1 / 2
    end
    # Rounding decides: [3 a; ā c] has the Schur complement c − 1/3 for
    # |a| = 1 and c = fl(1/3), which the working precision rounds to an
    # exact zero pivot. No extended precision factors it again (developer
    # notes §6, "Certified counts"): the count is uncertain, its bounds
    # holding the true one (1 in Float64, 0 in Float32, whose 1/3 rounds
    # up).
    for T in (Float32, Float64, ComplexF64)
        A = T[3 (T <: Complex ? im : 1); (T <: Complex ? -im : 1) 1/3]
        expected = big(real(A[2, 2])) < big(1) / 3 ? 1 : 0
        c = Quadratics._negativeInertia(A)
        @test c.low == 0 && c.high == 1 && c.low <= expected <= c.high
    end
    # An exact zero eigenvalue, which no precision certifies: its bounds.
    c = Quadratics._negativeInertia([1.0 1.0; 1.0 1.0])
    @test c.low == 0 && c.high == 1
    # Rows that are exactly zero are exact zero eigenvalues, set aside.
    @test Quadratics._negativeInertia([-1.0 0.0; 0.0 0.0]) ==
          Quadratics._Count(1)
end

@testset "a certified factorization's inverse, and the bound on that of each \
          matrix it is certified for" begin
    # Indefinite matrices, with pivots of order two and graded ones, and the
    # matrices within E of them. (A seed whose certificates stay far below
    # their limit by every backend's factorization, 0.02 at the most: the
    # graded ones of others are refused in single precision by LAPACK's.)
    Q, rng, N = Quadratics, Xoshiro(41), 12
    for T in MACHINE_TYPES, kind in (:dense, :hollow, :graded)
        H = rnd(rng, T, N, N)
        H = H .+ H'
        kind === :hollow && (H[diagind(H)] .= 0)
        scales = kind === :graded ? 10 .^ (4 .* rand(rng, real(T), N) .- 2) :
                                    ones(real(T), N)
        H = scales .* H .* scales'
        E = 100 * ε(T) .* abs.(H)
        F = Q._factorLBLt(H)
        inverse = Q._certifiedInverse(H, F, z -> E * z)
        @test inverse !== nothing
        z, Y = rand(rng, real(T), N), rnd(rng, T, N, 3)
        for _ in 1:5
            Δ = rnd(rng, T, N, N)
            Δ = E .* (Δ .+ Δ') ./ (abs.(Δ) .+ abs.(Δ'))
            @test all(abs.(inv(big.(H) .+ big.(Δ))) * big.(z) .<=
                      inverse.bound(z))
        end
        X = inv(big.(H)) * big.(Y)
        for j in axes(Y, 2)
            @test all(abs.(inverse.times(Y)[:, j] .- X[:, j]) .<=
                      100 * N * ε(T) .* inverse.bound(abs.(H) * abs.(X[:, j])))
        end
        # Nothing where a matrix within E is singular.
        @test Q._certifiedInverse(H, F, z -> abs.(H) * z) === nothing
    end
end

@testset "the pivoted factorization with a vector along ($T)" for
        T in (EXTENDED ? BACKENDS[1].eltypes : (Float64, ComplexF64))
    # c = Qz + ρ beside H = QΛQᴴ: nothing is left of c where H is invertible,
    # and what H does not reach where it is not; Λ and Q are those without it.
    rng = Xoshiro(4)
    for m in (1, 2, 3, 6, 9), deficient in (false, true)
        G = rnd(rng, T, m, deficient ? cld(m, 2) : m)
        signs = Diagonal(real(T).(rand(rng, (-1, 1), size(G, 2))))
        H = G * signs * G'
        H = (H + H') / 2
        c = deficient ? G * rnd(rng, T, size(G, 2)) : rnd(rng, T, m)
        Λ, Q, z, ρ = Quadratics._pivotedFactor(H, c, 1000 * ε(T))
        @test (Λ, Q) == Quadratics._pivotedFactor(H, 1000 * ε(T))
        @test norm(Q * z .+ ρ .- c) <= 1e4 * ε(T) * norm(c)
        @test norm(ρ) <= 1e6 * ε(T) * norm(c)
        deficient && m > 1 || continue
        # A direction that H does not reach stays in ρ.
        w = rnd(rng, T, m)
        w .-= G * (qr(G) \ w)
        ρ = last(Quadratics._pivotedFactor(H, c .+ w, 1000 * ε(T)))
        @test norm(w' * ρ .- w' * w) <= 1e6 * ε(T) * norm(w)^2
    end
end

@testset "a large core is factored by blocks where its pivots are resolved \
          ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    # As accurate to the sizes of the core's entries as the elimination by
    # steps, whose place it takes from `_BLOCKED_ORDER` on, with the signs of
    # the exact values; the grading is by powers of two over 2^±12.
    rng = Xoshiro(20)
    tol = 100 * ε(T)
    m = Quadratics._BLOCKED_ORDER + 12
    hermitian(A) = (A .+ A') ./ 2
    G, N = rnd(rng, T, m, m), real(T)(2) .^ rand(rng, -12:12, m)
    indefinite = hermitian(G)
    hollow = indefinite .- Diagonal(diag(indefinite))
    for H in (hermitian(G * G') + I, indefinite, hollow,
              N .* indefinite .* N')
        values, Q, rows = Quadratics._blockedElimination(H, tol)
        @test isperm(rows) && maximum(abs, Q) <= 10
        R, V, Λ = big.(H), big.(Q), big.(values)
        @test all(abs.(V * (Λ .* V') .- R) .<=
                  20 * ε(T) .* (abs.(R) .+ abs.(V) * (abs.(Λ) .* abs.(V)')))
        @test (count(>(0), values), count(<(0), values), 0) ==
              hermitianInertia(JuliaBackend(), R)
        order = sortperm(values)
        @test Quadratics._pivotedFactor(H, tol) ==
              (values[order], Q[:, order])
        c = rnd(rng, T, m)
        Λ, Q, z, ρ = Quadratics._pivotedFactor(H, c, tol)
        @test Λ == values[order] && norm(Q * z .+ ρ .- c) <=
              1e4 * ε(T) * norm(abs.(Q) * abs.(z))
    end
    # What a core of lower rank leaves is the steps' to decide.
    half = G[:, 1:m÷2]
    H = hermitian(half * half')
    @test Quadratics._blockedElimination(H, tol) === nothing
    @test length(first(Quadratics._pivotedFactor(H, tol))) == m ÷ 2
end

@testset "the terms that a pivot was summed from, over what is left of it \
          ($T)" for T in (Float32, Float64, ComplexF32, ComplexF64)
    # The elimination's measure of what the working precision may have lost
    # of a core (developer notes §6, "The core where its terms cancel"). A
    # stored entry is no sum: a pair of stored entries has no terms, however
    # far its values lie apart, and a pivot has those that the pivots before
    # it brought.
    R = real(T)
    tol, w = 100 * ε(T), R(2)^(precision(R) ÷ 2)
    ratio(H; options...) =
        last(Quadratics._pivotedElimination(Matrix{T}(H), tol; options...))
    @test ratio(R[w 1; 1 2/w]) == 0
    # A light value under a stiff core of rank one, w − w²/(w + 1); and with
    # as much standing beside each row.
    H = R[w w 0; w w+1 0; 0 0 1]
    @test w / 2 <= ratio(H) <= 2w
    @test ratio(H; beside = fill(w, 3)) <= 2
    # Entries that are sums count with their terms, unless they are stored.
    one_ = Matrix{R}(I, 3, 3)
    @test ratio(one_; magnitudes = fill(w, 3, 3)) >= w
    @test ratio(one_; magnitudes = one_, stored = trues(3, 3)) == 0
    # By blocks, to the order of the steps' (in a type that LAPACK has not).
    m = Quadratics._BLOCKED_ORDER + 12
    v = R(2)^(precision(R) ÷ 4)
    G = rnd(Xoshiro(21), T, m, m ÷ 2)
    stiff = Matrix(Hermitian(v .* (G * G') ./ m + I))
    blocked = last(Quadratics._blockedElimination(stiff, tol))
    wide = T <: Complex ? Complex{Twice64} : Twice64
    steps = last(Quadratics._pivotedElimination(Matrix{wide}(stiff),
                                                100 * ε(Twice64)))
    @test steps / 8 <= blocked <= 8 * steps && blocked >= v / 16
end

DEBUGGING &&
@testset "BigFloat reference: Float64 errors at the expected scale" begin
    # The pure-Julia BigFloat pipeline as a reference for the faer Float64 one:
    # the Float64 solve should be off by about cond(A)·eps, not more.
    rng = Xoshiro(24)
    n = 10
    M = randn(rng, n, n - 2)
    # rank n − 2 plus a small shift: cond ~1e7
    H = M * M' + 1e-6 * I
    b = randn(rng, n)
    xFaer = choleskySolve(H, b)
    xReference = choleskySolve(big.(H), big.(b))
    relativeError = Float64(norm(xFaer - xReference) / norm(xReference))
    conditionNumber = Float64(maximum(hermitianEigen(big.(H))[1]) /
                              minimum(hermitianEigen(big.(H))[1]))
    @test relativeError <= 100 * conditionNumber * eps(Float64)
    # the reference resolves the error
    @test relativeError > eps(Float64)
end

@testset "device backend (JLArray)" begin
    rng = Xoshiro(25)
    for T in (Float64, ComplexF64)
        tol = tolerance(T)
        A, B, x = rnd(rng, T, 5, 3), rnd(rng, T, 5, 4), rnd(rng, T, 5)
        Ad, Bd, xd = JLArray(A), JLArray(B), JLArray(x)
        P = multiply(Ad', Bd)
        @test P isa JLArray
        @test Array(P) ≈ A' * B rtol = tol
        C = JLArray(zeros(T, 3, 4))
        multiply!(C, Ad', Bd, 2, 0)
        @test Array(C) ≈ 2 * (A' * B) rtol = tol
        @test innerProduct(xd, xd) ≈ dot(x, x) rtol = tol

        # Small factorizations go through the host and come back on the device.
        H = randomHermitianPD(rng, T, 4)
        Hd, bd = JLArray(H), JLArray(rnd(rng, T, 4))
        for X in (solveLU(Hd, bd), choleskySolve(Hd, bd))
            @test X isa JLArray
            @test norm(H * Array(X) - Array(bd)) <=
                  tol * norm(H) * norm(Array(X))
        end
        X = solveLU(factorLU(Hd), bd)
        @test X isa JLArray && isequal(Array(X), Array(solveLU(Hd, bd)))
        Ud, σd, Vd = singularDecomposition(Ad)
        @test Ud isa JLArray && σd isa JLArray && Vd isa JLArray
        @test isequal(Array.((Ud, σd, Vd)), singularDecomposition(A))
        @test isequal(Array(singularValues(Ad)), singularValues(A))
        Ld, definite = factorCholesky(Hd)
        @test Ld isa JLArray && definite
        @test isequal(Array(Ld), factorCholesky(H)[1])
        Qd, Rd = columnQR(Ad; full = true)
        @test Qd isa JLArray && Rd isa JLArray
        @test isequal(Array.((Qd, Rd)), columnQR(A; full = true))
        X = solveTriangular(Hd, bd; upper = true, adjoint = true)
        @test X isa JLArray
        @test isequal(Array(X), solveTriangular(H, Array(bd); upper = true,
                                                adjoint = true))
        values, V = hermitianEigen(Hd)
        @test values isa JLArray && V isa JLArray
        @test Array(values) ≈ hermitianEigen(H)[1] rtol = tol
        @test isPositiveDefinite(Hd) && !isPositiveDefinite(-Hd)
    end
end

# -----------------------------------------------------------------------------
# Structured matrices, every host backend against Julia's built-ins
# -----------------------------------------------------------------------------

DEBUGGING &&
@testset "structured matrices: $(nameof(typeof(backend))), \
          $T" for (backend, T) in hostCases(MACHINE_TYPES)
    ε = eps(real(T))
    for family in FAMILIES, n in (1, 2, 20, 100), seed in 1:2
        rng = Xoshiro(seed)
        H = structuredMatrix(family, rng, T, n)
        B = randn(rng, T, n, 2)
        λLapack = eigvals(Hermitian(H))
        wellPosed = λLapack[1] > 0 && λLapack[end] / λLapack[1] * ε < 1e-2

        # Eigendecomposition: residual, orthonormality, and agreement with
        # LAPACK on the scale of Weyl's bound, at any conditioning.
        λ, V = hermitianEigen(backend, H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        @test maximum(abs, λ - λLapack) <= 10n * ε * norm(H)

        # Solves against the exact answer, where the problem is well posed
        # (positive definite and cond(H)·ε small in this precision).
        if wellPosed
            condition = λLapack[end] / λLapack[1]
            xExact = big.(H) \ big.(B)
            for x in (solveLU(backend, H, B), choleskySolve(backend, H, B))
                @test Float64(norm(big.(x) - xExact) / norm(xExact)) <=
                      20 * condition * ε
            end
        end
    end
end

DEBUGGING &&
@testset "structured matrices: BigFloat against \
          LinearAlgebra's generic routines" begin
    for T in (BigFloat, Complex{BigFloat}), family in FAMILIES, n in (1, 5, 20)
        rng = Xoshiro(1)
        H64 = structuredMatrix(family, rng, T <: Complex ? ComplexF64 : Float64,
                               n)
        H, B = T.(H64), T.(randn(rng, n, 2))
        ε = eps(BigFloat)
        condition = cond(H64)
        @test Float64(norm(solveLU(JuliaBackend(), H, B) - H \ B) /
                      norm(H \ B)) <= 20 * condition * ε
        @test Float64(norm(choleskySolve(JuliaBackend(), H, B) -
                           cholesky(Hermitian(H)) \ B) / norm(H \ B)) <=
              20 * condition * ε
        λ, V = hermitianEigen(JuliaBackend(), H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        # LinearAlgebra has no BigFloat eigensolver, so compare with Float64
        # LAPACK.
        @test Float64(maximum(abs, λ - eigvals(Hermitian(H64)))) <=
              10n * eps(Float64) * norm(H64)
    end
end

@testset "structured matrices: double-double \
          against BigFloat, $T" for T in DOUBLE_TYPES
    # No LAPACK in double-double, so the references are BigFloat:
    # LinearAlgebra's generic LU for solves, and the (separately validated)
    # BigFloat Jacobi method for eigenvalues.
    ε = eps(real(T))
    for family in FAMILIES, n in (1, 2, 20, 40)
        rng = Xoshiro(1)
        H = T.(structuredMatrix(family, rng,
                                T <: Complex ? ComplexF64 : Float64, n))
        B = T.(randn(rng, n, 2))
        λExact = hermitianEigen(JuliaBackend(), big.(H))[1]

        λ, V = hermitianEigen(H)
        @test norm(H * V - V * Diagonal(λ)) <= 10n * ε * norm(H)
        @test norm(V' * V - I) <= 50n * ε
        @test Float64(maximum(abs, big.(λ) - λExact)) <= 10n * ε * norm(H)

        condition = Float64(λExact[end] / λExact[1])
        if λExact[1] > 0 && condition * ε < 1e-2
            xExact = big.(H) \ big.(B)
            for x in (solveLU(H, B), choleskySolve(H, B))
                @test Float64(norm(big.(x) - xExact) / norm(xExact)) <=
                      20 * condition * ε
            end
        end
    end
end

DEBUGGING &&
@testset "precision ladder: Float64 fails where double-double succeeds" begin
    # The 12 × 12 Hilbert matrix, stored in Float64, has condition number
    # ~1.7e16: past what Float64 can resolve (cond·ε ≈ 4), well within
    # double-double (cond·ε ≈ 1e-15). The reference is exact for the stored
    # matrix.
    n = 12
    H = [1 / (i + j - 1) for i in 1:n, j in 1:n]
    b = ones(n)
    xExact = big.(H) \ big.(b)
    condition = Float64(cond(big.(H)))
    relativeError(x) = Float64(norm(big.(x) - xExact) / norm(xExact))
    errorFloat64 = relativeError(solveLU(H, b))                          # faer
    # pure Julia
    errorTwice = relativeError(solveLU(Twice64.(H), Twice64.(b)))
    @test errorTwice <= 20 * condition * eps(Twice64)
    @test errorFloat64 > 1000 * errorTwice
end
