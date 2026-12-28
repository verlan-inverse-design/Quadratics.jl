# Which columns leave in the quadratics of `coreTail.jl cost`, and whether
# their coefficients on the columns kept are short: why the remainder formed
# where a coefficient is inexact (`--lowr=whereInexact`) costs nothing for
# sums of two columns and its whole price for dense combinations. From the
# repository's root:
#
#     julia --project=ENV experimental/coreTail/costColumns.jl
#
# The columns and the core are `costQuadratic`'s of coreTail.jl (the same
# draws in the same order, at 10 000 rows and 4 and 24 columns), and the
# basis is made of them as `detailOf` makes one there: `_madeBasis` on the
# columns' Gram matrix, their core and offsets of zero. For each case: the
# columns kept and those that leave, the norms of both kinds, and for each
# column that leaves its coefficients on the kept ones, how many, and how
# many of them are short (the last 26 bits of the mantissa zero, the test
# of `whereInexact`).
using LinearAlgebra, Printf, Random
import Quadratics

# `costQuadratic`'s columns and core (coreTail.jl).
function costColumns(n::Int, p::Int, dense::Bool)::Tuple{Matrix, Matrix}
    rng = Xoshiro(n + p)
    kept = p - p ÷ 4
    U = zeros(n, p)
    U[:, 1:kept] .= rand(rng, -3:3, n, kept)
    for j in kept+1:p
        if dense
            U[:, j] .= view(U, :, 1:kept) * rand(rng, -2:2, kept)
        else
            a, b = rand(rng, 1:kept, 2)
            U[:, j] .= view(U, :, a) .+ rand(rng, (-1, 1)) .* view(U, :, b)
        end
    end
    B = randn(rng, p, p) ./ sqrt(p)
    return U, B * B' + I
end

short(x::Float64)::Bool =
    iszero(x) || isinteger(ldexp(significand(abs(x)), 52 - 26))
rounded(x)::String = string(round.(x; sigdigits = 4))

function caseLines(p::Int, dense::Bool)::Nothing
    U, C = costColumns(10^4, p, dense)
    basis = Quadratics._madeBasis(U, U' * U, C, zeros(p))
    made = p - p ÷ 4 + 1:p
    left = setdiff(1:p, basis.own)
    lengths(columns) = rounded(norm.(eachcol(U[:, columns])))
    println(dense ? "dense combinations" : "sums of two", ", ", p,
            " columns: the columns made of the others are ", made,
            "; the basis keeps ", basis.own, " and lets ", left, " leave")
    println("  norms of the columns that leave: ", lengths(left),
            "; of those made of the others: ", lengths(made))
    for j in left
        nonzero = filter(!iszero, basis.R[:, j])
        println("  column ", j, ": ", length(nonzero), " coefficients, ",
                count(short, nonzero), " of them short; the first: ",
                rounded(nonzero[1:min(4, end)]))
    end
    return nothing
end

println("# costColumns.jl: Quadratics at ",
        strip(read(`git -C $(pkgdir(Quadratics)) rev-parse --short HEAD`,
                   String)), "; Julia ", VERSION)
for dense in (false, true), p in (4, 24)
    caseLines(p, dense)
end
