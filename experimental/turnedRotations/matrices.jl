# The matrices that turnedRotations.jl is measured and tested on
# (measure.jl, tests.jl): included after the module, with `Twice` (the
# extended type of Float64) and LinearAlgebra and Random in scope.

# Random entries of T, generic past Float64's last place.
generic(rng, ::Type{T}, dims::Int...) where {T<:Real} =
    T.(randn(rng, dims...)) .+ T.(randn(rng, dims...)) .* T(2.0^-53) .+
    T.(randn(rng, dims...)) .* T(2.0^-106)
generic(rng, ::Type{Complex{T}}, dims::Int...) where {T<:Real} =
    complex.(generic(rng, T, dims...), generic(rng, T, dims...))


# A Hermitian matrix of T with the eigenvalues `values`, by a unitary Q of
# random entries (in BigFloat, rounded once).
function withValues(rng, ::Type{T}, values::Vector)::Matrix{T} where {T}
    n = length(values)
    wide = T <: Complex ? Complex{BigFloat} : BigFloat
    Q = Matrix(qr(generic(rng, wide, n, n)).Q)
    A = Q * Diagonal(BigFloat.(values)) * Q'
    return T.((A + A') / 2)
end

# As the wall's: Ṽᴴ(A − μ)Ṽ for K columns of Ṽ on 3K rows, A symmetric of
# order one and μ at a quarter of its spectrum's width: eigenvalues of both
# signs, none special.
function wallLike(rng, ::Type{T}, n::Int)::Matrix{T} where {T}
    V = generic(rng, T, 3n, n)
    A = generic(rng, T, 3n, 3n)
    S = V' * ((A + A') / 2 - real(T)(sqrt(3n) / 2) * I) * V
    return (S + S') / 2
end

# Graded: D B D with D of powers of two from 1 down to 10^-decades (up to
# 1 where `rising`) and B of unit diagonal, definite (off-diagonal entries
# of size 0.3/n) or with both signs on its diagonal.
function graded(rng, ::Type{T}, n::Int, decades::Int, definite::Bool;
                rising::Bool = false)::Matrix{T} where {T}
    R = real(T)
    steps = round.(Int, decades .* log2(10) .* (0:n-1) ./ max(n - 1, 1))
    rising && reverse!(steps)
    d = [ldexp(one(R), -step) for step in steps]
    B = (R(3) / (10n)) .* generic(rng, T, n, n)
    B = (B + B') / 2
    B[diagind(B)] .= definite ? ones(R, n) : R.(rand(rng, (-1, 1), n))
    A = d .* B .* transpose(d)
    return (A + A') / 2
end

# The families: a name, a matrix, and whether it is graded (its small
# eigenvalues measured by their own size).
function families(rng)::Vector{Tuple{String, Matrix, Bool}}
    D = Twice
    list = Tuple{String, Matrix, Bool}[]
    add!(name, A; graded = false) = push!(list, (name, A, graded))
    for n in (9, 16, 25)
        add!("as the wall's, order $n", wallLike(rng, D, n))
        spread = collect(range(-1.0, 2.0; length = n)) .+ 0.01
        add!("negative and positive, none zero, order $n",
             withValues(rng, D, spread))
        add!("one eigenvalue zero, order $n",
             withValues(rng, D, [0.0; spread[2:end]]))
        add!("zero eigenvalues (rank $(n - 3)), order $n",
             let B = D.(rand(rng, -3:3, n, n - 3))
                 Matrix(B * Diagonal(D.(rand(rng, (-1, 1), n - 3))) * B')
             end)
        add!("a cluster of four within 1e-20, order $n",
             withValues(rng, D, [fill(big(1.0), 4) .+ big(10.0)^-20 .* (0:3);
                                 collect(range(big(2.0), big(3.0);
                                               length = n - 4))]))
        add!("four equal eigenvalues, order $n",
             withValues(rng, D, [fill(1.0, 4);
                                 collect(range(2.0, 3.0; length = n - 4))]))
        add!("graded over 30 decades, definite, order $n",
             graded(rng, D, n, 30, true); graded = true)
        add!("graded over 30 decades, both signs, order $n",
             graded(rng, D, n, 30, false); graded = true)
        add!("graded over 30 decades, rising, order $n",
             graded(rng, D, n, 30, true; rising = true); graded = true)
        add!("graded over 12 decades, definite, order $n",
             graded(rng, D, n, 12, true); graded = true)
        add!("complex, as the wall's, order $n",
             wallLike(rng, Complex{D}, n))
        add!("complex, graded over 30 decades, order $n",
             graded(rng, Complex{D}, n, 30, true); graded = true)
    end
    for n in 1:7
        add!("as the wall's, order $n (not turned)", wallLike(rng, D, n))
    end
    for n in (9, 16)
        add!("BigFloat, as the wall's, order $n", wallLike(rng, BigFloat, n))
        add!("BigFloat, entries of 2^1400, order $n",
             wallLike(rng, BigFloat, n) .* ldexp(big(1.0), 1400))
        add!("BigFloat, graded over 30 decades, order $n",
             graded(rng, BigFloat, n, 30, true); graded = true)
        add!("BigFloat, graded over 800 decades, order $n",
             graded(rng, BigFloat, n, 800, true); graded = true)
        add!("BigFloat, complex, as the wall's, order $n",
             wallLike(rng, Complex{BigFloat}, n))
    end
    return list
end
