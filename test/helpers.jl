# The helpers the test files share: the tiers and the backends, random
# instances, tolerances and the dense references. runtests.jl includes this
# file before the test files, so that each of them also runs alone after it
# (runtests.jl takes the files to run as arguments); a helper that one file
# uses stays in that file.

# =============================================================================
# The tiers and the backends; random quadratics and tolerances
# =============================================================================

# The test tiers. A check up the chain flags what goes wrong lower down it,
# so the standard tier, the default, runs the checks at the top of each
# chain: the Lagrangian and its slots against dense references, the lifted
# and held programs, the barrier model's loop, the randomized campaigns and
# the manual; and one compact check of each contract that nothing above
# reaches (the public interface and its refusals, the backends, a device,
# the high-precision types). The debugging tier (QUADRATICS_DEBUGGING=true)
# adds the fine-grained batteries below them, which pinpoint an error: the
# testsets marked DEBUGGING and the files of DEBUGGING_FILES (runtests.jl).
# Test time is almost all compilation, one specialization per element type,
# backend and structure, so the tiers split by element type as well: both
# run every battery twice, in Float64 on the CPU and in ComplexF64 on
# JLArrays, so real and complex arithmetic, the host and a device each run
# once. Outside src/linalg/ the package is one code path for both kinds of
# array; the debugging tier tests the backends' own routines in every
# element type (test_linalg.jl), and compact testsets run every operation
# once in the high-precision types. The extended tier
# (QUADRATICS_EXTENDED=true, run nightly in CI) runs the debugging tier's
# batteries in every element type, on both kinds of array where the type
# allows, with the full grids of the precision measurements behind the
# developer notes.
const EXTENDED = get(ENV, "QUADRATICS_EXTENDED", "false") == "true"
const DEBUGGING = EXTENDED ||
                  get(ENV, "QUADRATICS_DEBUGGING", "false") == "true"

# Backends: a name, an adaptor, the array type the backend keeps its arrays
# in, whether its kernels may fuse a multiply and an add, and the element
# types to test there. CUDA's compiler fuses (FMA contraction) where the host
# and JLArrays do not, so a result can round once on a GPU where the host
# rounds twice: there an exact comparison with the host allows that rounding
# (developer notes §9).
const BACKENDS = NamedTuple[
    (name = "CPU", to = identity, array = Array, fuses = false,
     eltypes = EXTENDED ? (Float64, Twice64, BigFloat, ComplexF64,
                           Complex{Twice64}, Complex{BigFloat}) :
                          (Float64,)),
    (name = "JLArray", to = x -> adapt(JLArray, x), array = JLArray,
     fuses = false, eltypes = EXTENDED ? (Float64, ComplexF64) :
                                         (ComplexF64,))]
# A real GPU, when runtests.jl has loaded CUDA.jl (QUADRATICS_CUDA=true), in
# real and complex arithmetic in every tier: a run opted into for the device
# covers there what the standard and debugging tiers split between the CPU
# and JLArrays. It comes last, so the lists below that pick backends by
# position keep theirs.
CUDA_TESTS && push!(BACKENDS, (name = "CuArray", to = x -> adapt(CuArray, x),
                               array = CuArray, fuses = true,
                               eltypes = (Float64, ComplexF64)))

# A backend's double-precision machine floats, for the batteries that leave
# the high-precision types to their own testsets, and the single-precision
# counterparts, for the batteries about Float32.
machineTypes(B) = filter(T -> T in (Float64, ComplexF64), B.eltypes)
singleTypes(B) = map(T -> T <: Complex ? ComplexF32 : Float32, machineTypes(B))

# The element types of the batteries whose claims are about precision (the
# solvers on plain quadratics; a Lagrangian's certificates and its Hessian's
# energy split): on the CPU they keep Twice64 outside the extended tier,
# where a tolerance written for Float64 passes every test in Float64.
precisionTypes(B) = B.name == "CPU" && !EXTENDED ? (B.eltypes..., Twice64) :
                                                   B.eltypes

# The element types of the batteries on mixed quadratics, whose element type
# is real and whose complex parts are of its complex type: the real types of
# a backend's element types, so that the standard and debugging tiers run
# them in Float64 on the CPU and on JLArrays alike.
mixedTypes(B) = Tuple(unique(map(real, B.eltypes)))

# The backends of a testset written in one real element type. On JLArrays it
# is a specialization that no battery outside the extended tier shares, so
# there it runs on the CPU; and the backend of the testsets about Float32,
# for the same reason one outside it, the device's. A run with CUDA, opted
# into for the device, takes both to CuArrays too (developer notes §9).
const REAL_BACKENDS = EXTENDED ? BACKENDS : [BACKENDS[1]; BACKENDS[3:end]]
const SINGLE_BACKENDS = EXTENDED ? BACKENDS : BACKENDS[2:end]

# Whether a JLArray can hold elements of type T: only types stored inline.
# BigFloat is not (JLArrays refuses it on Julia 1.10, and from JLArrays 0.5
# its kernels are compiled through KernelAbstractions' POCL backend, which
# cannot call MPFR), so the CPU testsets move such data to JLArrays only for
# the other types.
jlArraysHold(T::Type)::Bool = isbitstype(T)

# Whether the CPU's dense routines are faer's, the default where its library
# is built. OpenBLAS's, behind the LAPACK backend, round by the processor, the
# operands' alignment and the block's width (developer notes §8), so a test
# that compares bit for bit across storage (a slot's views against new
# arrays, a block of columns against each alone), or a cost that rounding
# steers, claims that on faer, where these instances keep it, and agreement
# to rounding on LAPACK.
onFaer()::Bool = cpuBackend() isa FaerBackend

# The CPU backends of machine floats that this install runs: faer only where
# its library is built, so that the tests pass where Rust is not installed
# (developer notes §8). A testset that compares the two, or names faer,
# loops over these.
const CPU_BACKENDS = Quadratics._faerLibraryBuilt() ?
                     (FaerBackend(), LapackBackend()) : (LapackBackend(),)

# Random data of element type T, drawn in Float64/ComplexF64 and converted.
rnd(rng, T, dims...) = T.(randn(rng, T <: Complex ? ComplexF64 : Float64,
                                dims...))

function randomQuadratic(rng, T, n; linear = true, diagonal = true, rank = 2)
    RealT = real(T)
    b = linear ? rnd(rng, T, n) : nothing
    D = diagonal ? Diagonal(rnd(rng, RealT, n)) : nothing
    lowRank = nothing
    if rank > 0
        M = rnd(rng, T, rank, rank)
        lowRank = LowRank(rnd(rng, T, n, rank), rnd(rng, T, rank), M + M')
    end
    return Quadratic{T}(n; c = rnd(rng, RealT), b, D, lowRank)
end

# Every combination of absent and present components.
const STRUCTURES = vec([
    (linear = l, diagonal = g, rank = r) for
    l in (false, true), g in (false, true), r in (0, 2)])

tolerance(T) = 1e3 * eps(real(T))

# Scalar results can cancel to far below the size of their terms, so compare
# them on the scale of the terms: |Tr(Q̂X̂)| ≤ ‖Q̂‖_F ‖X̂‖_F.
agree(a, b, scale, T) = abs(a - b) <= tolerance(T) * scale

# Whether two scalars agree to a tolerance as `isapprox` defines it for
# numbers: equal, or finite with |x − y| ≤ max(atol, rtol·max(|x|, |y|)).
# A scalar that is or may be of a high-precision type is compared with
# this, which asks of every type what it says. (The `isapprox` of the
# double-double tier's first supplier passed two numbers whose first words
# were equal, whatever rtol asked: a scalar held to a few of that type's ε
# by `≈` was held to Float64's; developer notes §9.)
within(x::Number, y::Number; rtol::Real = 0, atol::Real = 0)::Bool =
    x == y || (isfinite(x) && isfinite(y) &&
               abs(x - y) <= max(atol, rtol * max(abs(x), abs(y))))
# Arrays compare norms, as `isapprox` does whatever the element type, so
# that a check of a scalar or an array reads the same.
within(x::AbstractArray, y::AbstractArray; rtol::Real = 0,
       atol::Real = 0)::Bool = isapprox(x, y; rtol, atol)

# Whether a and b are the same: of one type and equal field by field, arrays
# entry for entry on the host (isequal, so that signed zeros count).
function sameStructure(a, b)::Bool
    typeof(a) == typeof(b) || return false
    a isa AbstractArray{<:Number} &&
        return size(a) == size(b) && isequal(Array(a), Array(b))
    a isa AbstractArray &&
        return size(a) == size(b) &&
               all(sameStructure(x, y) for (x, y) in zip(a, b))
    (a isa Number || !isstructtype(typeof(a)) || nfields(a) == 0) &&
        return isequal(a, b)
    return all(i -> sameStructure(getfield(a, i), getfield(b, i)),
               1:nfields(a))
end

# Dense CPU copy of a lifted array, homogeneous row first.
dense(F̂::Lifted) = vcat(transpose(Array(F̂.top)), Array(F̂.body))

# =============================================================================
# Dense references
# =============================================================================

# The dense homogeneous matrix Q̂ of a quadratic, q(x) = x̂ᴴQ̂x̂ for
# x̂ = (1, x), entry by entry from its stored parts on the host, each converted
# to BigFloat before any arithmetic, and the magnitude of every entry's terms,
# which sizes the rounding of an operation. The parts: the constant and the
# linear part; the diagonal, part by part with its offsets,
# −(x − o)ᴴD(x − o); the couplings, on a rule's port j through the rows of
# Lⱼ (x_kᴴ ξ (Lⱼx_l) for pₗ = j); the factor groups on their supports; and
# each rule term's R(ϑ) from the rule's matrices (denseRule), whose
# magnitudes are those of its entries. No code of the package forms an
# entry, so Q̂ is the reference for every operation, homogeneousMatrix's
# included; a new part of a quadratic gets its loop here. Returns (Q̂, the
# magnitudes).
function denseHomogeneous(q)
    qc = adapt(Array, q)
    n, layout = qc.n, qc.layout
    T = eltype(qc) <: Complex ? Complex{BigFloat} : BigFloat
    Q, M = zeros(T, n + 1, n + 1), zeros(BigFloat, n + 1, n + 1)
    function add!(i, j, v)
        Q[i, j] += v
        M[i, j] += abs(v)
    end
    # Block k's rows of Q̂, whose first row is the homogeneous one.
    rows(k) = 1 + layout.offsets[k] .+ (1:layout.sizes[k])
    add!(1, 1, big(qc.c))
    for i in 1:(qc.b === nothing ? 0 : n)
        add!(1 + i, 1, big(qc.b[i]))
        add!(1, 1 + i, conj(big(qc.b[i])))
    end
    if qc.offsets !== nothing          # −(x − o)ᴴD_t(x − o), part by part
        for part in qc.offsets, i in 1:n
            dᵢ, oᵢ = big(part.d[i]), big(part.o[i])
            add!(1 + i, 1 + i, -dᵢ)
            add!(1 + i, 1, dᵢ * oᵢ)
            add!(1, 1 + i, conj(dᵢ * oᵢ))
            add!(1, 1, -dᵢ * abs2(oᵢ))
        end
    elseif qc.D !== nothing
        for i in 1:n
            add!(1 + i, 1 + i, -big(qc.D.diag[i]))
        end
    end
    ruleOn = Dict(block => term for term in something(qc.rules, ())
                  for block in term.blocks)
    for x in something(qc.couplings, ())
        k, l = rows(x.k), rows(x.l)
        if x.ports == (1, 1)
            for (r, c, ξ) in zip(x.rows, x.cols, x.ξ)
                add!(k[r], l[c], -big(ξ))
                add!(l[c], k[r], -conj(big(ξ)))
            end
        elseif x.ports[1] == 1         # the rule on block l: ξ (Lⱼx_l)_c
            L = portMatrix(ruleOn[x.l].rule, x.ports[2], BigFloat)
            for (r, c, ξ) in zip(x.rows, x.cols, x.ξ), j in eachindex(l)
                v = big(ξ) * L[c, j]
                add!(k[r], l[j], -v)
                add!(l[j], k[r], -conj(v))
            end
        elseif x.ports[2] == 1         # the rule on block k: (Lⱼx_k)_rᴴ ξ
            L = portMatrix(ruleOn[x.k].rule, x.ports[1], BigFloat)
            for (r, c, ξ) in zip(x.rows, x.cols, x.ξ), j in eachindex(k)
                v = conj(L[r, j]) * big(ξ)
                add!(k[j], l[c], -v)
                add!(l[c], k[j], -conj(v))
            end
        else
            error("denseHomogeneous: a coupling between two rules' ports")
        end
    end
    for group in something(qc.lowRank, ())
        index = vcat(1, reduce(vcat, (collect(rows(k)) for k in group.support)))
        Û = vcat(big.(group.β)', big.(group.U))      # ζ = Uᴴx + β = Ûᴴx̂
        C = big.(group.C)
        Q[index, index] .-= Û * C * Û'
        M[index, index] .+= abs.(Û) * abs.(C) * abs.(Û)'
    end
    for term in something(qc.rules, ())
        R = denseTermRule(term, BigFloat)
        index = reduce(vcat, [collect(rows(k)) for k in term.blocks])
        Q[index, index] .-= R
        M[index, index] .+= abs.(R)
    end
    return Q, M
end

# The equalities a quadratic is held to (`Equalities`), F̂ᴴx̂ = 0 for
# x̂ = (1, x): the homogeneous columns f̂ = (conj(φ), f) of its equality
# groups, in their order, from the groups' stored parts on the host, each
# entry converted to BigFloat ((n + 1) × m; no code of the package places a
# row). For a quadratic on one field (a mixed one's are its realification's).
function denseEqualities(q)
    qc = adapt(Array, q)
    n, layout = qc.n, qc.layout
    T = eltype(qc) <: Complex ? Complex{BigFloat} : BigFloat
    rows(k) = 1 + layout.offsets[k] .+ (1:layout.sizes[k])
    columns = Vector{T}[]
    for group in something(qc.lowRank, ())
        Quadratics.isEquality(group) || continue
        index = reduce(vcat, (collect(rows(k)) for k in group.support))
        for j in axes(group.U, 2)
            column = zeros(T, n + 1)
            column[1] = conj(big(group.β[j]))
            column[index] .= big.(group.U[:, j])
            push!(columns, column)
        end
    end
    return isempty(columns) ? zeros(T, n + 1, 0) : reduce(hcat, columns)
end

# The reference of a quadratic held to equalities, in BigFloat from its
# stored parts (`denseHomogeneous`, `denseEqualities`): the function's
# constant c, linear part b and A (q(x) = c + 2Re(bᴴx) − xᴴAx, the factor
# groups' offsets expanded), the equalities' F and φ, an orthonormal basis
# Z of S's directions {v : Fᴴv = 0}, the eigenvalues of ZᴴAZ with their
# vectors in the quadratic's coordinates, and the saddle-point matrix
# K = [A F; Fᴴ 0], whose solves give the maximizer over S, K⁻¹[b; −φ], and
# the fields of W, K⁻¹[W; 0], with its condition number in the 1-norm.
function heldReference(q)
    Q, _ = denseHomogeneous(q)
    c, A, b = real(Q[1, 1]), -Q[2:end, 2:end], Q[2:end, 1]
    F̂ = denseEqualities(q)
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, m = size(F)
    Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, m+1:n]
    restricted = Z' * A * Z
    values, vectors = m < n ?
        hermitianEigen(JuliaBackend(), (restricted .+ restricted') ./ 2) :
        (BigFloat[], zeros(eltype(F), 0, 0))
    K = [A F; F' zeros(eltype(F), m, m)]
    condition = Float64(opnorm(K, 1) * opnorm(inv(K), 1))
    return (; c, A, b, F, φ, Z, values, vectors = Z * vectors, K, condition,
            n, m)
end

# The eigenvalues of A (on the equalities' directions) that a bracket is
# held to: computed far above T's precision (`exactly`), since a bracket in
# BigFloat is narrower than a reference at BigFloat's own precision is right.
exactValues(qc, T) = exactly(() -> heldReference(qc).values, T)

# What a check whose bracket comes from its vector says of λ_min (beside
# rule parts, and ShiftInvertDavidson's without them), `values` the
# eigenvalues of A (on the equalities' directions) in BigFloat: its bracket
# holds the least and its λ, and where the lower end is the enclosure's it
# is no wider than the allowance at both ends with the rounding of the ends
# and the vector's part, which a residual of `residual`·‖A‖ leaves.
function enclosureChecks(check, values, T; residual = 0)
    lower, upper = check.bracket
    (; enclosure) = check.details
    scale = maximum(abs, values)
    @test lower <= first(values) <= upper
    @test lower <= check.λ <= upper
    @test upper - check.λ <= 2 * enclosure.allowance + 2 * ε(T) * scale
    enclosure.lower === :enclosed && @test upper - lower <=
        8 * enclosure.allowance + (8 * ε(T) + residual) * scale
    return enclosure
end

# The maximizer over S and the fields of W, by the saddle-point matrix.
onS(ref) = (ref.K \ [ref.b; -ref.φ])[1:ref.n]
fieldsOnS(ref, W) = (ref.K \ [big.(W); zeros(eltype(ref.K), ref.m,
                                              size(W, 2))])[1:ref.n, :]

# The count of m equalities of element type T, as `equalityCount` gives it.
equalitiesOf(::Type{T}, m) where {T} =
    T <: Complex ? (real = 0, complex = m) : (real = m, complex = 0)

# The columns of a matrix as a sorted list, for comparing two sets of
# equalities whatever their order.
columnSet(F) = sort([F[:, j] for j in axes(F, 2)];
                    by = column -> (real.(column), imag.(column)))

# Whether two sets of dense equalities agree, column for column after
# sorting, each entry within tolerance(T) of its size (exactly for
# tol = 0).
function sameEqualities(F, G, T; tol = tolerance(T))
    size(F) == size(G) || return false
    return all(all(abs.(f .- g) .<= tol .* max.(abs.(f), abs.(g)))
               for (f, g) in zip(columnSet(F), columnSet(G)))
end

# The rows of a homogeneous array (first row the homogeneous one) on the
# blocks `blocks` of `layout`, in their order.
homogeneousRows(layout, blocks) =
    vcat(1, reduce(vcat, (1 .+ collect(blockRange(layout, k))
                          for k in blocks); init = Int[]))

ε(T) = eps(real(T))

# Run f, the computation of a reference, at a precision far above T's: as it
# is for every type but BigFloat, and at four times BigFloat's precision for
# it, whose default 256 bits are its own working precision. A BigFloat
# operation rounds to the precision in force when it runs, whatever its
# operands', so the stored data, converted exactly, give the reference at
# that precision; ε(T) is taken outside.
exactly(f, T::Type) = real(T) <: BigFloat ?
                      setprecision(f, BigFloat, 4 * precision(BigFloat)) : f()

# The exact A and the linear part, b − Σ_g U_gC_gβ_g with the offsets' D∘o,
# from the dense homogeneous matrix.
function exactSystem(q)
    Q, _ = denseHomogeneous(q)
    return -Q[2:end, 2:end], Q[2:end, 1]
end

exactEigen(q) = hermitianEigen(JuliaBackend(), exactSystem(q)[1])

# Whether InertiaCount's `above` tells where λ > 0 lies, the least eigenvalue
# of a quadratic of element type T that `check(method)` counts: that it
# reaches half of λ is certified, by one count, and that it reaches half as
# much again is not.
function countsAbove(check, λ, T)::Bool
    RealT = real(T)
    lower, upper = RealT(λ / 2), RealT(3 * λ / 2)
    reached = check(InertiaCount(T; above = lower))
    missed = check(InertiaCount(T; above = upper))
    return reached.status === :definite && reached.iterations == 1 &&
           reached.bracket == (RealT(Float64(lower)), RealT(Inf)) &&
           missed.status === :singular && missed.negativeCount == 0 &&
           missed.bracket[1] <= 0 && missed.bracket[2] == Float64(upper)
end

# The relative error, or the absolute one when the reference is zero.
function relativeError(x, reference)
    difference = norm(big.(Array(x)) - reference)
    return Float64(iszero(norm(reference)) ? difference :
                   difference / norm(reference))
end

# A quadratic that a block plan splits (developer notes §6, "Block plans"),
# for the preconditioner that keeps columns of the factored part (§7, "The
# set-up by the block plan"): forty blocks of six coordinates in clusters
# of five, a diagonal in [1, 2], a factor group of rank two on each block
# and one of rank one on each pair of neighbouring blocks of a cluster,
# all of positive cores; one column of a small negative core on every
# block (`left`), which `:positive` leaves out; and with `wide`, two
# columns of positive cores on every block, which a plan sets in its
# border. `flips` diagonal entries are negative and large, the first
# coordinate of the second cluster and of those after it, beyond what
# every column adds there: the pointwise part with any positive columns
# has exactly that many negative eigenvalues. With `empty` the diagonal is
# zero on the first block, which fewer positive columns touch than it has
# coordinates: that matrix is singular. With `faint` it is a quarter of
# the direct solve's window there, 25ε·d_max: eigenvalues within the
# window of zero, far enough from it for a count at zero to be certified.
# Returns the quadratic, its parts (`parts`, `groups`), the number of its
# columns of positive cores and the flipped coordinates.
function splitQuadratic(rng, T; wide = false, flips = 0, empty = false,
                        faint = false)
    RealT = real(T)
    blocks, size, per = 40, 6, 5
    n = blocks * size
    d = RealT.(1 .+ rand(rng, n))
    groups = LowRank[]
    for k in 1:blocks
        push!(groups, LowRank(rnd(rng, T, size, 2), zeros(T, 2),
                              Matrix{T}(Diagonal(RealT[3, 2]));
                              support = [k]))
    end
    for k in 1:blocks-1
        k % per == 0 && continue
        push!(groups, LowRank(rnd(rng, T, 2 * size, 1), zeros(T, 1),
                              fill(T(2), 1, 1); support = [k, k + 1]))
    end
    wide && push!(groups, LowRank(rnd(rng, T, n, 2) ./ RealT(sqrt(n)),
                                  zeros(T, 2),
                                  Matrix{T}(Diagonal(RealT[5, 4]))))
    left = LowRank(rnd(rng, T, n, 1) ./ RealT(2 * sqrt(n)), zeros(T, 1),
                   fill(T(-1 // 4), 1, 1))
    flipped = [1 + (cluster - 1) * per * size for cluster in 2:flips+1]
    d[flipped] .= RealT.(-1000 .* (1 .+ rand(rng, flips)))
    empty && (d[1:size] .= 0)
    faint && (d[1:size] .= 25 * eps(RealT) * maximum(abs, d))
    parts = (; b = rnd(rng, T, n), D = d, blockSizes = fill(size, blocks))
    return (; q = Quadratic{T}(n; parts..., lowRank = [groups; left]), parts,
            groups = [groups; left], left,
            positive = 2 * blocks + (blocks - blocks ÷ per) + 2 * wide,
            flipped)
end

# The pairings of the moment's columns ẑ₀ = (1, x) and ẑₖ = (0, yₖ), the
# columns of Y, with underlying constraints given as quadratics, densely:
# Re(ẑₖᴴQ̂ᵢẑₗ) from each constraint's dense homogeneous matrix
# (denseHomogeneous) by explicit products in BigFloat, and the magnitude of
# each pairing's terms, |ẑₖ|ᵀM̂ᵢ|ẑₗ| with M̂ᵢ the magnitudes of Q̂ᵢ's entries'
# terms. Returns (P, M), each count × (1 + K) × (1 + K), as pairings! lays
# them out.
function densePairings(constraints, x, Y)
    K = size(Y, 2)
    W = eltype(x) <: Complex || eltype(Y) <: Complex ? Complex{BigFloat} :
                                                         BigFloat
    Ẑ = [one(W) zeros(W, 1, K); W.(Array(x)) W.(Array(Y))]
    P = zeros(BigFloat, length(constraints), 1 + K, 1 + K)
    M = zeros(BigFloat, length(constraints), 1 + K, 1 + K)
    for (i, q) in enumerate(constraints)
        Q̂, M̂ = denseHomogeneous(q)
        P[i, :, :] .= real.(Ẑ' * Q̂ * Ẑ)
        M[i, :, :] .= abs.(Ẑ)' * M̂ * abs.(Ẑ)
    end
    return P, M
end

# =============================================================================
# Instances
# =============================================================================

# The Lagrangian of subset sum at λ: −(sᵀx − v)² + Σₖ λₖ(xₖ − xₖ²).
subsetSumLagrangian(s, v, λ) = weightedSum([1, 1],
                                           [Quadratic(length(s);
                                                      lowRank = LowRank(s, -v)),
                                            Quadratic(length(s); b = λ ./ 2,
                                                      D = Diagonal(λ))])

# A positive definite quadratic: positive diagonal and positive semidefinite
# core.
function definiteQuadratic(rng, T, n; rank = 2, shift = 1.0)
    M = rnd(rng, T, rank, rank)
    return Quadratic{T}(n; c = rnd(rng, real(T)), b = rnd(rng, T, n),
                        D = Diagonal(real(T).(shift .+ rand(rng, n))),
                        lowRank = LowRank(rnd(rng, T, n, rank),
                                          rnd(rng, T, rank), Hermitian(M * M')))
end

# An auxiliary block y of n coordinates coupled entrywise to x, as level one's
# pairs are (developer notes §6): the quadratic on the blocks [x, y] with the
# diagonal μ on y and ξᵢ coupling xᵢ to yᵢ, to be summed with terms placed on
# x. Where x's diagonal is λ, |ξᵢ|² < λᵢμᵢ keeps every pair definite.
function auxiliaryBlock(T, μ, ξ)
    n = length(μ)
    return Quadratic{T}(2n; D = Diagonal(real(T).(vcat(zeros(n), μ))),
                        couplings = PointwiseCoupling(1, 2, T.(ξ)),
                        blockSizes = [n, n])
end

# Near the wall: a diagonal on [1, 2] and a factored part of rank r with a
# negative core, the diagonal shifted (in BigFloat) so that λ_min(A) = θ.
# Returns q and the exact eigendecomposition of A, ascending.
function wallQuadratic(rng, T, n, r, θ)
    RealT = real(T)
    d = RealT.(range(1, 2; length = n))
    U = rnd(rng, T, n, r)
    C = -Matrix{RealT}(I, r, r)
    b = rnd(rng, T, n)
    q₀ = Quadratic{T}(n; b, D = Diagonal(d), lowRank = LowRank(U, C))
    λ₀ = first(exactEigen(q₀)[1])
    q = Quadratic{T}(n; b, D = Diagonal(RealT.(big.(d) .+ (big(θ) - λ₀))),
                     lowRank = LowRank(U, C))
    return q, exactEigen(q)
end

# A coupled, blocked quadratic: groups on parts of the layout and couplings that
# form components of sizes 2 to 5 (pairs, a chain across three blocks, a
# component closed by two couplings on one pair), and a group with a negative
# core on every block. `shift` moves the diagonal: at 8, A ≻ 0; at 0 and −1, A
# is indefinite.
function coupledQuadratic(rng, T, shift; rank = 2, n₁ = 4)
    sizes = [n₁, n₁, 3, 3]
    n = sum(sizes)
    # pairs
    couplings = [PointwiseCoupling(1, 2, rnd(rng, T, n₁)),
                 PointwiseCoupling(3, 4, [1, 3], [2, 1], rnd(rng, T, 2)),
                 # joins a pair to a chain
                 PointwiseCoupling(2, 3, [1], [1], rnd(rng, T, 1)),
                 # closes another component
                 PointwiseCoupling(4, 1, [3], [2], rnd(rng, T, 1))]
    M = rnd(rng, T, rank, rank)
    groups = [LowRank(rnd(rng, T, n₁, rank), rnd(rng, T, rank),
                      Hermitian(M * M'); support = [1]),
              LowRank(rnd(rng, T, 6, 1), rnd(rng, T, 1), ones(real(T), 1, 1);
                      support = [3, 4]),
              # every block, indefinite
              LowRank(rnd(rng, T, n, 1), rnd(rng, T, 1),
                      -fill(real(T)(0.05), 1, 1))]
    return Quadratic{T}(n; c = rnd(rng, real(T)), b = rnd(rng, T, n),
                        D = Diagonal(real(T).(shift .+ rand(rng, n))),
                        lowRank = groups, couplings, blockSizes = sizes)
end

# K blocks of `rows` rows, each with a positive diagonal and a group of `r`
# columns with a positive core, held to one equality with an offset: over
# all the blocks, which nothing else joins, or on the blocks `on` alone.
function tiedBlocks(rng, T, K; rows = 16, r = 2, on = nothing)
    n = rows * K
    held = on === nothing ? n : rows * length(on)
    groups = [LowRank(rnd(rng, T, rows, r), rnd(rng, T, r),
                      Matrix{T}(I, r, r); support = [k]) for k in 1:K]
    return Quadratic{T}(n; b = rnd(rng, T, n),
                        D = Diagonal(real(T).(1 .+ rand(rng, n))),
                        blockSizes = fill(rows, K),
                        lowRank = [groups;
                                   Quadratics.Equalities(
                                       rnd(rng, T, held, 1), rnd(rng, T, 1);
                                       support = on)])
end

# A definite quadratic whose blocks fall into chunks that nothing joins: 12
# blocks, factor groups on single blocks and on pairs, 25 columns in all
# (more than one chunk takes of them, developer notes §6, "Many small
# chunks"), and blocks 4 and 8 without a group. Seven columns are stiff, of
# cores about `stiff` beside a diagonal of order one, on blocks 1, 2 and 3,
# 9 and 12; block 9's has the sign `sign`. With `offsets` the diagonal is
# in two parts of offsets of their own, one on some blocks alone.
function stiffBlocksQuadratic(rng, T; stiff = 1e10, sign = 1, offsets = false)
    RealT = real(T)
    sizes = [6, 4, 7, 5, 8, 4, 6, 5, 7, 4, 6, 8]
    n = sum(sizes)
    cores = [[1] => stiff .* [1, 2, 3], [2, 3] => [stiff, 5stiff, 1, 0.5],
             [5] => [1, 0.5, 2, 1], [6, 7] => [1, 2, 0.5, 1],
             [9] => [sign * stiff, 1, 2], [10, 11] => [1, 2, 1, 0.5, 1.5],
             [12] => [2stiff, 1]]
    groups = [LowRank(rnd(rng, T, sum(sizes[support]), length(core)),
                      rnd(rng, T, length(core)),
                      Matrix{T}(Diagonal(RealT.(core))); support)
              for (support, core) in cores]
    d = RealT.(1 .+ rand(rng, n))
    some = [2, 5, 12]
    layout = BlockLayout(sizes)
    o, d₂ = zeros(T, n), zeros(RealT, n)
    for k in some
        o[blockRange(layout, k)] .= rnd(rng, T, sizes[k])
        d₂[blockRange(layout, k)] .= 1
    end
    D = offsets ? [OffsetDiagonal(d, rnd(rng, T, n)),
                   OffsetDiagonal(d₂, o; support = some)] : Diagonal(d)
    return Quadratic{T}(n; b = rnd(rng, T, n), D, lowRank = groups,
                        blockSizes = sizes, completeSquares = false)
end

# A quadratic whose couplings form larger, irregular components: random partial
# maps on three blocks, several on one pair, with a group on blocks 1 and 3 and
# one on every block.
function sparseCoupledQuadratic(rng, T, shift; m = 12)
    p = min(8, m)
    couplings = [PointwiseCoupling(k, l, randperm(rng, m)[1:p],
                                   randperm(rng, m)[1:p], rnd(rng, T, p))
                 for (k, l) in ((1, 2), (2, 3), (1, 3), (1, 2))]
    groups = [LowRank(rnd(rng, T, 2m, 2), rnd(rng, T, 2),
                      Matrix{real(T)}(I, 2, 2); support = [1, 3]),
              LowRank(rnd(rng, T, 3m, 1), rnd(rng, T, 1),
                      -fill(real(T)(0.05), 1, 1))]
    return Quadratic{T}(3m; b = rnd(rng, T, 3m),
                        D = Diagonal(real(T).(shift .+ rand(rng, 3m))),
                        lowRank = groups, couplings, blockSizes = fill(m, 3))
end

# Hermitian test matrices of size n, exactly Hermitian as the routines assume.
function structuredMatrix(family, rng, T, n)
    R = real(T)
    spread(a, b) = n == 1 ? [exp10(a)] : exp10.(range(a, b; length = n))
    Q = Matrix(qr(randn(rng, T, n, n)).Q)
    withSpectrum(λ) = (H = Q * Diagonal(T.(λ)) * Q'; (H + H') / 2)
    if family == :random                                     # well-conditioned
        M = randn(rng, T, n, n)
        return (M + M') / 2 + 2n * I
    # eigenvalues down to ε^(1/2)/100
    elseif family == :psdWall
        return withSpectrum(spread(0, log10(sqrt(eps(R))) - 2))
    # eigenvalues 1 and 2, repeated
    elseif family == :repeated
        return withSpectrum([i <= n ÷ 2 ? 1 : 2 for i in 1:n])
    # D·H·D, D from 1e-2 to 1e2
    elseif family == :badlyScaled
        M = randn(rng, T, n, n)
        D = Diagonal(T.(spread(-2, 2)))
        S = D * (M * M' + n * I) * D
        return (S + S') / 2
    # A_λ = diag(λ) + ssᵀ, integer s
    elseif family == :lagrangian
        s = T.(rand(rng, 1:2^10, n))
        return Diagonal(T.(rand(rng, n) .+ 0.1)) + s * s'
    end
end

const FAMILIES = (:random, :psdWall, :repeated, :badlyScaled, :lagrangian)

# =============================================================================
# Lagrangians
# =============================================================================

using Quadratics: Lagrangian, ConstraintFamily, DiagonalFamily, ProductFamily,
    Equalities,
    PointwiseFamily, ScalarConstraint, StaleEvalSlotError, DualCertificates,
    SolveSetup, wallSpan, assemble!,
    certificates, gradient!, errors!, pairings!,
    setMultipliers!,
    hessianColumns!, directionQuadratic!,
    updateRepresentative!, compress!, addWallSource!, removeWallSource!,
    setWallMagnitudes!, accept!, currentEvalSlot, quadratic, moments,
    multipliers, multiplierIndices, activeMultipliers, labels, definiteness,
    wallDirection, wallSources, SolveResult, EigenResult

# The binary constraints xᵢ(1 − xᵢ) = 0 as a family with vector r.
binaryFamily(T, n; weights = nothing, into = nothing) =
    DiagonalFamily(zeros(real(T), n), fill(T(1 // 2), n), ones(real(T), n);
                   label = :equality, weights, into)

# The subset-sum objective −|sᵀx − v|² (sᴴx for complex T).
subsetSumObjective(T, s, v; blockSizes = nothing) =
    Quadratic{T}(length(s); lowRank = LowRank(T.(s), T(-v)), blockSizes)

# Level one of subsetSum.tex: the objective, the binary family, the four
# interval product families with vectors r₁, …, r₄, and the scalar interval
# constraint (1ᵀx − l)(u − 1ᵀx) ≥ 0. Returns the objective and the families.
function levelOne(rng, T, s, v; l, u)
    n = length(s)
    allOnes, zero = ones(T, n), zeros(T, n)
    product(side, t, a, α) = ProductFamily(side, t, a, α; label = :inequality,
                                           weights = rand(rng, n))
    families = [binaryFamily(T, n; weights = 0.5 .+ rand(rng, n)),
                product(allOnes, zero, allOnes, T(-l)),
                product(allOnes, zero, -allOnes, T(u)),
                product(-allOnes, allOnes, allOnes, T(-l)),
                product(-allOnes, allOnes, -allOnes, T(u)),
                ScalarConstraint(
                    Quadratic{T}(n; lowRank = LowRank([((allOnes, T(-l)),
                                                        (-allOnes, T(u)))];
                                                      weights = [-1]));
                    label = :inequality)]
    return subsetSumObjective(T, s, v), families
end

# Level one's five families with the vectors `vectors[f]` as their first
# representatives, and its scalar interval constraint.
function levelOneWith(T, n, l, u, vectors)
    allOnes, zero = ones(T, n), zeros(T, n)
    product(side, t, a, α, r) = ProductFamily(side, t, a, α;
                                              label = :inequality, weights = r)
    return [binaryFamily(T, n; weights = vectors[1]),
            product(allOnes, zero, allOnes, T(-l), vectors[2]),
            product(allOnes, zero, -allOnes, T(u), vectors[3]),
            product(-allOnes, allOnes, allOnes, T(-l), vectors[4]),
            product(-allOnes, allOnes, -allOnes, T(u), vectors[5]),
            ScalarConstraint(
                Quadratic{T}(n; lowRank = LowRank([((allOnes, T(-l)),
                                                    (-allOnes, T(u)))];
                                                  weights = [-1]));
                label = :inequality)]
end

# Level one with m instances of each of its five families, instance i of
# family f written with the vector r[f][i], and the reference in which every
# instance is a family of its own, with a compressed constraint of its own:
# family (f − 1)m + i of the reference is instance i of family f, so the
# multipliers λ of the two are laid out alike. `stores` is the first's alone.
function instancePair(rng, T, to, m; n = 7, l = 2.0, u = 5.0, stores = 1,
                      options...)
    s = Float64.(rand(rng, 1:40, n))
    objective = subsetSumObjective(T, s, floor(sum(s) / 2) + 1)
    r = [[0.25 .+ rand(rng, n) for _ in 1:m] for _ in 1:5]
    λ = [1.0, 0.3, 0.2, 0.4, 0.1, 0.6]
    L = Lagrangian(to(objective), levelOneWith(T, n, l, u, first.(r));
                   multipliers = λ, instances = m, stores, options...)
    for f in 1:5, i in 2:m
        updateRepresentative!(L, f, r[f][i]; instance = i)
    end
    separate = ConstraintFamily[]
    for f in 1:5, i in 1:m
        push!(separate, levelOneWith(T, n, l, u,
                                     [r[g][g == f ? i : 1] for g in 1:5])[f])
    end
    push!(separate, levelOneWith(T, n, l, u, first.(r))[6])
    start = zeros(5m + 1)
    start[1:m:5m] .= λ[1:5]
    start[end] = λ[6]
    S = Lagrangian(to(objective), separate; multipliers = start, options...)
    return L, S, r
end

# Solve the evaluation slot's quadratic and return the certificates.
function solved!(L, evalSlot; kwargs...)
    assemble!(L, evalSlot)
    solve!(L, evalSlot; kwargs...)
    return certificates(L, evalSlot)
end

# The scaled fields Y = Ŷ diag(μ) of a solved slot, on the host.
scaledFields(L, k) = Array(moments(L, k)[2]) .* transpose(wallSources(L)[2])

# The Hessian of the penalized dual D̆ in the global multipliers at a solved
# evaluation slot, formed as a dual program forms it (developer notes §10,
# "Products for a dual program"): the columns G of the active multipliers
# (`hessianColumns!`), their solves at the slot, Z = A_λ⁻¹G
# (`solve!(Z, L, k, G)`, with `options`: the method, the wall's span, the
# directions to deflate), and H_ij = 2 Re Σₖ ĝ_{i,k}ᴴz_{j,k}, summed on the
# host and symmetrized, in the layout of `multipliers` (zero in the rows and
# columns of inactive multipliers). The tests that need a Hessian to check
# something else take this one; the package's own forms of it (`hessian!`,
# `hessianTimes!`) were retired on 2026-12-21.
function columnsHessian(L, evalSlot; workspace = 1, options...)
    x, Ŷ = moments(L, evalSlot)
    active = findall(activeMultipliers(L))
    m, K = length(active), size(Ŷ, 2)
    G = hessianColumns!(similar(x, eltype(x), length(x), m * (1 + K)), L,
                        evalSlot; workspace)
    Z = solve!(similar(G), L, evalSlot, G; workspace, options...).x
    G, Z = Array(G), Array(Z)
    RealT = real(eltype(x))
    Hm = zeros(RealT, m, m)
    for k in 0:K
        block = k*m+1:(k+1)*m
        Hm .+= 2 .* real.(G[:, block]' * Z[:, block])
    end
    layout = length(activeMultipliers(L))
    H = zeros(RealT, layout, layout)
    H[active, active] .= (Hm .+ Hm') ./ 2
    return H
end

# A program held to equalities, reduced to S, in BigFloat: the dense
# homogeneous matrix Q̂ of its slot's quadratic and, for each active
# multiplier, its index in the layout with its term's dense matrix on the
# whole layout (`terms`), the equalities' dense columns F̂
# (`denseEqualities`), and the unit wall sources Ŵ (n × K) of magnitudes μ.
# With q(x) = c + 2Re(bᴴx) − xᴴAx the quadratic of Q̂, F and φ the
# equalities' and Z an orthonormal basis of S's directions,
# A_S⁺ = Z(ZᴴAZ)⁻¹Zᴴ inverts A there, and
#
# - `x`, `D`: the maximizer over S, x₀ + A_S⁺(b − Ax₀) from any x₀ ∈ S, and
#   the dual value q(x);
# - `Ŷ`, `R`: the unit fields A_S⁺Ŵ and the energy Σₖ μₖ²ŵₖᴴŷₖ;
# - `values`: the eigenvalues of ZᴴAZ, ascending;
# - `g`, `H`: the gradient and the Hessian of the penalized dual D + R in
#   the active multipliers, by their indices in the layout: with the moment
#   F̂ₘ = [(1, x) (0, μₖŷₖ)…] and term j's dense matrix Q̂ⱼ,
#   gⱼ = tr(F̂ₘᴴQ̂ⱼF̂ₘ) and H_ij = 2 Re tr(ĜᵢᴴA_S⁺Ĝⱼ), Ĝⱼ the body of Q̂ⱼF̂ₘ;
# - `condition`, `scale`: the condition number of the saddle-point matrix
#   [A F; Fᴴ 0] in the 1-norm, and the size of the dual value's terms.
function programOnS(Q̂, terms, F̂, Ŵ, μ)
    c, A, b = real(Q̂[1, 1]), -Q̂[2:end, 2:end], Q̂[2:end, 1]
    F, φ = F̂[2:end, :], conj.(F̂[1, :])
    n, count = size(F)
    W = eltype(Q̂)
    Z = (qr(F).Q * Matrix{W}(I, n, n))[:, count+1:n]
    restricted = Z' * A * Z
    restricted = (restricted .+ restricted') ./ 2
    values = hermitianEigen(JuliaBackend(), restricted)[1]
    inverse = Z * (restricted \ Matrix(Z'))
    x₀ = -F * ((F' * F) \ φ)
    x = x₀ .+ inverse * (b .- A * x₀)
    K = length(μ)
    Ŷ = inverse * Ŵ
    D = c + 2 * real(b' * x) - real(x' * A * x)
    R = sum(k -> μ[k]^2 * real(Ŵ[:, k]' * Ŷ[:, k]), 1:K; init = zero(c))
    moment = hcat(vcat(1, x), vcat(zeros(W, 1, K), Ŷ .* transpose(μ)))
    g = Dict(index => real(tr(moment' * Q̂ⱼ * moment))
             for (index, Q̂ⱼ) in terms)
    bodies = Dict(index => (Q̂ⱼ * moment)[2:end, :] for (index, Q̂ⱼ) in terms)
    H = Dict((i, j) => 2 * real(tr(bodies[i]' * inverse * bodies[j]))
             for i in keys(bodies), j in keys(bodies))
    saddle = [A F; F' zeros(W, count, count)]
    condition = Float64(opnorm(saddle, 1) * opnorm(inv(saddle), 1))
    scale = Float64(abs(c) + 2 * abs.(b)' * abs.(x) +
                    abs.(x)' * abs.(A) * abs.(x))
    return (; c, A, b, F, φ, Z, inverse, x, Ŷ, D, R, values, g, H, bodies,
            condition, scale, n, count, active = first.(terms))
end

# The direction v turned by the angle θ toward a random direction beside it,
# a unit vector: the wall's direction as a check's eigenvector names it, or
# as the fields of an earlier point do (the spans of the batteries on the
# keyword `wall`).
function turned(rng, v, θ)
    other = rnd(rng, eltype(v), length(v))
    other .-= v .* (dot(v, other) / dot(v, v))
    return cos(θ) .* normalize(v) .+ sin(θ) .* normalize(other)
end

# The stored wall sources of a Lagrangian in BigFloat: the unit directions
# and the magnitudes.
storedSources(L) = (big.(Array(wallSources(L)[1])), big.(wallSources(L)[2]))

# A Lagrangian whose slot is at the wall: a diagonal and a factor group on
# each of six blocks of four, with binary families on blocks 2 and 5, the
# first one's multiplier −t lowering block 2's diagonal until
# λ_min(A_λ) = sign·target·‖A_λ‖ (Newton's iteration on the concave
# λ_min(t), in BigFloat, from the t that makes the block's own matrix
# singular). Without `everyBlock` A_λ is block diagonal: the wall's
# direction v lies on block 2 alone, which the second family does not
# touch, and the span's columns, equalities on every block, are the only
# group there; with it a factor group on every block spreads v over the
# blocks, and the span's columns stand beside it. With `equalities`, the
# objective is held to that many equalities on every block, random columns
# with random offsets, and the wall is that of A_λ on S: the least
# eigenvalue of A_λ on S's directions against the largest (the iteration
# on the restriction's λ_min(t)), v a unit direction of S. Two wall
# sources, the first with a share of v. Returns the Lagrangian with slot 1
# assembled, and v on the host.
function wallLagrangian(rng, T, to; sign = 1, blockPath = :whole,
                        everyBlock = false, target = 1e3 * ε(T),
                        equalities = 0)
    RealT = real(T)
    n, sizes = 24, fill(4, 6)
    groups = [LowRank(rnd(rng, T, 4, 1), [zero(T)],
                      fill(T(1 + 9rand(rng)), 1, 1); support = [k])
              for k in 1:6]
    everyBlock && push!(groups, LowRank(rnd(rng, T, n, 1) ./ 4, [zero(T)],
                                        ones(T, 1, 1)))
    equalities > 0 &&
        (groups = [groups; Equalities(rnd(rng, T, n, equalities),
                                      rnd(rng, T, equalities))])
    objective = Quadratic(n; b = rnd(rng, T, n),
                          D = Diagonal(RealT.(1 .+ 9 .* rand(rng, n))),
                          lowRank = groups, blockSizes = sizes)
    t, v = exactly(T) do
        on(k) = Diagonal([i in 4k-3:4k for i in 1:n])
        A₀ = exactSystem(objective)[1] + on(5) / 2
        # A_λ as the wall reads it: itself, or its restriction to S's
        # directions in an orthonormal basis Z of them.
        Z, onS = I, identity
        if equalities > 0
            F = denseEqualities(objective)[2:end, :]
            Z = (qr(F).Q * Matrix{eltype(F)}(I, n, n))[:, equalities+1:n]
            onS = A -> (M = Z' * A * Z; (M + M') / 2)
        end
        t = hermitianEigenvalues(JuliaBackend(),
                                 Hermitian(A₀[5:8, 5:8]))[1]
        vector = nothing
        for _ in 1:200
            values, vectors = hermitianEigen(JuliaBackend(),
                                             onS(A₀ - t * on(2)))
            vector = Z * vectors[:, 1]
            gap = values[1] - sign * target * values[end]
            abs(gap) <= target * values[end] / 1e8 && break
            t += gap / sum(abs2, vector[5:8])
        end
        t, vector
    end
    # In T's precision: a BigFloat computed at a higher one is rounded by a
    # sum, not by T's constructor.
    v = T.(v) .+ zero(T)
    families = (binaryFamily(T, 4; into = [2]), binaryFamily(T, 4; into = [5]))
    L = Lagrangian(to(objective), families;
                   multipliers = [RealT(-t) + zero(RealT), RealT(1 // 2)],
                   wallCapacity = 2, blockPath)
    addWallSource!(L, to(v .+ T(3 // 10) .* rnd(rng, T, n)); μ = 0.7)
    addWallSource!(L, to(rnd(rng, T, n)); μ = 0.4)
    assemble!(L, 1)
    return L, v
end

# What the batteries on `wall` run on slot 1 of a Lagrangian at the wall,
# with the wall's span named (`wall`, or nothing), before they measure it
# (`wallSlotErrors`, and a held Lagrangian's in test_heldLagrangian.jl):
# the check, the solve and its moments, the Hessian's columns G of the
# active multipliers with the slot's solve of them, and the Hessian formed
# from them (`columnsHessian`). The solve fills a setup (`setup`, returned),
# which the operations after it take, and its span with it.
function wallSlotOperations(L, T, to, wall; method, check)
    n = L.objective.n
    active = findall(activeMultipliers(L))
    assemble!(L, 1)
    checked = definiteCheck!(L, 1; method = check, wall)
    setup = SolveSetup()
    stationary, fields = solve!(L, 1; method, wall, setup)
    x, Ŷ = moments(L, 1)
    H = columnsHessian(L, 1; method, setup)
    K = length(wallSources(L)[2])
    G = hessianColumns!(to(zeros(T, n, length(active) * (1 + K))), L, 1)
    solved = solve!(similar(G), L, 1, G; method, setup)
    return (; checked, stationary, fields, x, Ŷ, H, active, K, G, solved,
            setup)
end

# The solve of a caller's columns G at slot 1 by `method` through the setup
# of the slot's solve (`setup`, which names its span) and through one of the
# call's own with the same span, and whether the two agree: the solutions
# bit for bit, the statuses, the iterations and the residuals (on LAPACK
# the residual, from products with other arrays, to an ulp).
function keptAgainstFresh(L, G, setup; method, options...)
    RealT = real(eltype(G))
    kept = solve!(similar(G), L, 1, G; method, setup, options...)
    fresh = solve!(similar(G), L, 1, G; method, wall = wallSpan(setup),
                   options...)
    same = isequal(Array(kept.x), Array(fresh.x)) &&
           kept.status === fresh.status &&
           kept.iterations == fresh.iterations &&
           (isequal(kept.residual, fresh.residual) ||
            !onFaer() && abs(kept.residual - fresh.residual) <= eps(RealT))
    return (; kept, fresh, same)
end

# The underlying constraints of a built-in family, each a quadratic on the
# family's own blocks built from the family's data: the reference of the
# pairings (densePairings) and of the full dual's operations (a
# ScalarConstraint's is its quadratic; a PointwiseFamily's on blocks of one
# field).
function underlyingConstraints(family)
    data = adapt(Array, family.data)
    R = family.representative
    n, sizes, T = R.n, R.layout.sizes, eltype(R)
    unit(i) = T.(1:n .== i)
    if family isa DiagonalFamily
        return [Quadratic{T}(n; c = data.c₀[i], b = data.b₀[i] .* unit(i),
                             D = data.d₀[i] .* real.(unit(i)))
                for i in 1:family.count]
    elseif family isa ProductFamily
        return [Quadratic{T}(n; blockSizes = sizes, lowRank = LowRank(
                    [((conj(data.s[i]) .* unit(data.rows[i]), data.t[i]),
                      (data.a, data.α))]; weights = [-1]))
                for i in 1:family.count]
    elseif family isa PointwiseFamily
        (; c, B, D, pairs, Ξ) = data
        count = family.count
        at(i) = 1:count .== i          # constraint i's coordinate of a block
        coupled(i) = isempty(pairs) ? nothing :
                     [PointwiseCoupling(k, l, T.(Ξ[:, p] .* at(i)))
                      for (p, (k, l)) in enumerate(pairs)]
        return [Quadratic{T}(n; blockSizes = sizes, c = c[i],
                             b = T.(vec(B .* at(i))),
                             D = real.(vec(D .* at(i))),
                             couplings = coupled(i))
                for i in 1:count]
    end
    return [adapt(Array, data.q)]
end

# Point errors that no closed form knows: a built-in family's function behind
# a wrapper, so that what the family's errors give without a closed form
# (the polarization, the probes) is what runs.
struct OpaqueErrors{F}
    errors::F
end
(e::OpaqueErrors)(E, x, Y) = e.errors(E, x, Y)
Adapt.@adapt_structure OpaqueErrors

# =============================================================================
# Rule parts
# =============================================================================

using Quadratics: RuleTerm, DiagonalParameter, PortParameter, DenseRule,
    DensePortRule, ImproperParameter, RulePart, OperatorRule, PortRule,
    RuleCouplingError,
    RuleUnsupportedError, applyRule!, ruleFactorization, ruleInertia,
    hasRuleFactorization, rulePreconditioner, ruleNormBound, absorb!,
    combineParameters!, parameterSize, absorbsPorts, portCount,
    TwoPathDavidson, ShiftInvertDavidson, CertifiedDavidson

using Quadratics: checkRule, RuleReport

randomHermitian(rng, T, m) = (M = rnd(rng, T, m, m); (M + M') / 2)

# Per-pixel Hermitian blocks, m × r × r, real on the diagonal.
function randomPortBlocks(rng, T, m, r; scale = 1)
    blocks = zeros(T, m, r, r)
    for j in 1:r, l in j:r
        if j == l
            blocks[:, j, j] .= scale .* real.(rnd(rng, T, m))
        else
            v = scale .* rnd(rng, T, m)
            blocks[:, j, l] .= v
            blocks[:, l, j] .= conj.(v)
        end
    end
    return blocks
end

# The dense R(ϑ) of a reference rule, from its matrices, in the working
# precision W (the rule's own by default; BigFloat for an exact reference of
# the stored data).
denseRule(rule::DenseRule, ϑ::DiagonalParameter, W = nothing) =
    _as(W, ϑ.weight) .* _as(W, Array(rule.R₀)) + Diagonal(_as(W, Array(ϑ.d)))
function denseRule(rule::DensePortRule, ϑ::PortParameter, W = nothing)
    blocks = _as(W, Array(ϑ.blocks))
    m, r = size(blocks, 1), size(blocks, 2)
    Φ = [j == 1 ? Matrix{eltype(blocks)}(I, m, m) :
                  _as(W, Array(rule.ports[j - 1])) for j in 1:r]
    return sum(Φ[j]' * Diagonal(blocks[:, j, l]) * Φ[l] for j in 1:r, l in 1:r)
end
portMatrix(rule::DensePortRule, j, W = nothing) =
    _as(W, Array(rule.ports[j - 1]))
# The dense operator of a rule term: its rule's R(ϑ) on one block, and over
# variable fields the blocks R_fg = Σⱼₗ Lⱼᴴ Diagonal(ϑ[:, (f − 1)r + j,
# (g − 1)r + l]) Lₗ from the port matrices, first principles for the
# package's batched products.
function denseTermRule(term::Quadratics.RuleTerm, W = nothing)
    length(term.blocks) == 1 && return denseRule(term.rule, term.ϑ, W)
    blocks = _as(W, Array(term.ϑ.blocks))
    m, fields = size(blocks, 1), length(term.blocks)
    r = size(blocks, 2) ÷ fields
    Φ = [j == 1 ? Matrix{eltype(blocks)}(I, m, m) :
                  portMatrix(term.rule, j, W) for j in 1:r]
    R = zeros(eltype(blocks), fields * m, fields * m)
    for f in 1:fields, g in 1:fields, j in 1:r, l in 1:r
        R[(f - 1) * m .+ (1:m), (g - 1) * m .+ (1:m)] .+=
            Φ[j]' * Diagonal(blocks[:, (f - 1) * r + j, (g - 1) * r + l]) *
            Φ[l]
    end
    return R
end
# A complex rule in a mixed quadratic's realification (realified.jl): R(ϑ)
# and its ports on interleaved rows, with the improper part's
# Bx̄ = Σⱼₗ Lⱼᴴ(conj(Kⱼₗ) ∘ conj(Lₗx)), from the rule's matrices.
function denseRule(ρ::Quadratics._RealifiedRule, ϑ, W = nothing)
    proper = ϑ isa ImproperParameter ? ϑ.proper : ϑ
    R = denseRule(ρ.rule, proper, W)
    m = size(R, 1)
    B = zeros(complex(eltype(R)), m, m)
    if ϑ isa ImproperParameter && !isempty(ϑ.K)
        K = _as(W, Array(ϑ.K))
        Φ = [j == 1 ? Matrix{eltype(B)}(I, m, m) : portMatrix(ρ.rule, j, W)
             for j in 1:size(K, 2)]
        for j in eachindex(Φ), l in eachindex(Φ)
            B .+= Φ[j]' * Diagonal(conj.(K[:, j, l])) * conj.(Φ[l])
        end
    end
    return realifiedMatrix(R, B)
end
portMatrix(ρ::Quadratics._RealifiedRule, j, W = nothing) =
    realifiedMatrix(portMatrix(ρ.rule, j, W))

# The real matrix of x ↦ Ax + B conj(x) on interleaved rows (each
# coordinate's real and imaginary parts side by side), by its 2 × 2 blocks
# [Re A + Re B  −Im A + Im B; Im A + Im B  Re A − Re B].
function realifiedMatrix(A::AbstractMatrix, B = zeros(eltype(A), size(A)))
    R = zeros(real(eltype(A)), 2 .* size(A))
    for i in axes(A, 1), j in axes(A, 2)
        a, b = A[i, j], B[i, j]
        R[2i - 1, 2j - 1] = real(a) + real(b)
        R[2i - 1, 2j] = -imag(a) + imag(b)
        R[2i, 2j - 1] = imag(a) + imag(b)
        R[2i, 2j] = real(a) - real(b)
    end
    return R
end
# x in the working precision: as it is, or converted to W (complex(W) for
# complex x).
_as(::Nothing, x) = x
_as(W::Type, x::Number) = x isa Complex ? complex(W)(x) : W(x)
_as(W::Type, x::AbstractArray) =
    eltype(x) <: Complex ? complex(W).(x) : W.(x)

# The dense A of a quadratic, rule parts included, and its linear part, from
# the dense homogeneous matrix: rounded once to the quadratic's element type,
# or in BigFloat with W = BigFloat (the exact ones of the stored data).
function denseRuleA(q; W = nothing)
    A = -denseHomogeneous(q)[1][2:end, 2:end]
    return W === nothing ? eltype(q).(A) : _as(W, A)
end
function denseLinear(q; W = nothing)
    b = denseHomogeneous(q)[1][2:end, 1]
    return W === nothing ? eltype(q).(b) : _as(W, b)
end

# A quadratic with a rule on block 1 (m coordinates) and package blocks
# around it, the shapes the coupled methods meet:
#
# - `kind`: :operator (a DenseRule) or :ports (a DensePortRule with r ports);
# - `pairs`: block 2 (n₂) coupled to block 3 (n₃) entrywise, the package's
#   pairs; `chains`: block 4 (n₄) coupled to block 3 as well, so that
#   y₂ᵢ–y₃ᵢ–y₄ᵢ are components of three (the sparse engine);
# - every package block coupled to the rule at its pixels i on port 1 (block
#   2) and, for :ports, on port 2 (block 3), so that each component touches
#   one pixel;
# - a diagonal, a linear part and factor groups: one on every block, one on
#   blocks 1 and 3 with an indefinite core, one on the package side.
#
# `shift` moves the package's diagonal (and the rule's) up, for definiteness.
# `extra`: more groups, made from the layout's sizes (equalities, for a
# quadratic with rule parts held to them).
function ruleQuadratic(rng, T; kind = :operator, m = 6, n₂ = 4, n₃ = 3,
                       n₄ = 0, r = 2, pairs = true, factorization = true,
                       preconditioner = :spectral, shift = 0.0,
                       couplingScale = 0.5, rank = 2, groups = true,
                       ruleCouplings = true, extra = sizes -> [])
    RealT = real(T)
    sizes = n₄ > 0 ? [m, n₂, n₃, n₄] : [m, n₂, n₃]
    n = sum(sizes)
    couplings = PointwiseCoupling[]
    pairs && push!(couplings, PointwiseCoupling(
        2, 3, 1:min(n₂, n₃), 1:min(n₂, n₃),
        couplingScale .* rnd(rng, T, min(n₂, n₃))))
    n₄ > 0 && push!(couplings, PointwiseCoupling(
        3, 4, 1:min(n₃, n₄), 1:min(n₃, n₄),
        couplingScale .* rnd(rng, T, min(n₃, n₄))))
    if ruleCouplings
        push!(couplings, PointwiseCoupling(
            2, 1, 1:min(n₂, m), 1:min(n₂, m),
            couplingScale .* rnd(rng, T, min(n₂, m))))
        kind === :ports && push!(couplings, PointwiseCoupling(
            3, 1, 1:min(n₃, m), 1:min(n₃, m),
            couplingScale .* rnd(rng, T, min(n₃, m)); ports = (1, 2)))
    end
    if kind === :operator
        rule = DenseRule(randomHermitian(rng, T, m); factorization,
                         preconditioner)
        ϑ = DiagonalParameter(RealT(1.5), RealT.(shift .+ randn(rng, m)))
    else
        rule = DensePortRule((0.5 .* rnd(rng, T, m, m) for _ in 2:r)...;
                             factorization, preconditioner)
        blocks = randomPortBlocks(rng, T, m, r)
        blocks[:, 1, 1] .+= shift
        ϑ = PortParameter(blocks)
    end
    lowRank = LowRank[]
    if groups && rank > 0
        M = rnd(rng, T, rank, rank)
        push!(lowRank, LowRank(rnd(rng, T, n, rank), rnd(rng, T, rank),
                               Hermitian(M * M')))
        push!(lowRank, LowRank(rnd(rng, T, m + n₃, 2), rnd(rng, T, 2),
                               T[1 0; 0 -1] ./ 2; support = [1, 3]))
        push!(lowRank, LowRank(rnd(rng, T, n₂ + n₃, 1), rnd(rng, T, 1),
                               ones(T, 1, 1); support = [2, 3]))
    end
    c, b = randn(rng), rnd(rng, T, n)
    d = RealT.(shift .+ randn(rng, n))
    append!(lowRank, extra(sizes))
    return Quadratic{T}(n; c, b, D = d,
                        lowRank = isempty(lowRank) ? nothing : lowRank,
                        couplings = isempty(couplings) ? nothing : couplings,
                        blockSizes = sizes,
                        rules = RuleTerm(1, rule, ϑ))
end

# A user-defined rule from the minimal interface: an OperatorRule that only
# multiplies by a dense R₀ (no preconditioner, no factorization, no bounds).
struct ProductsOnlyRule{TM} <: OperatorRule
    R₀::TM
end
Quadratics.applyOperator!(Y, rule::ProductsOnlyRule, X) =
    multiply!(Y, rule.R₀, X)
Adapt.adapt_structure(to, rule::ProductsOnlyRule) =
    ProductsOnlyRule(adapt(to, rule.R₀))

# A rule whose factorization reports a perturbed pivot (as PARDISO's or
# cuDSS's would): its solves hold, its counts certify nothing.
struct PerturbingRule{TR} <: OperatorRule
    inner::TR
end
Quadratics.applyOperator!(Y, rule::PerturbingRule, X) =
    Quadratics.applyOperator!(Y, rule.inner, X)
Quadratics.hasRuleFactorization(::PerturbingRule) = true
struct PerturbedFactorization{F}
    inner::F
end
Quadratics.ruleFactorization(rule::PerturbingRule, ϑ, σ) =
    PerturbedFactorization(Quadratics.ruleFactorization(rule.inner, ϑ, σ))
LinearAlgebra.ldiv!(Y, F::PerturbedFactorization, X) = ldiv!(Y, F.inner, X)
Quadratics.ruleInertia(F::PerturbedFactorization) =
    Quadratics.ruleInertia(F.inner)
Quadratics.perturbedPivots(::PerturbedFactorization) = 1

# A port rule that factors its proper parameters only (as a solver of the
# complex form alone would: hasImproperFactorization false). On a mixed
# layout its block is solved by MINRES where the reduced parameter is
# improper, and counted only where it is proper.
struct ProperOnlyRule{TR} <: PortRule
    inner::TR
end
Quadratics.portCount(rule::ProperOnlyRule) = portCount(rule.inner)
Quadratics.applyPort!(Y, rule::ProperOnlyRule, j, X) =
    Quadratics.applyPort!(Y, rule.inner, j, X)
Quadratics.applyPortAdjoint!(Y, rule::ProperOnlyRule, j, X) =
    Quadratics.applyPortAdjoint!(Y, rule.inner, j, X)
Quadratics.portNormBound(rule::ProperOnlyRule, j::Integer) =
    Quadratics.portNormBound(rule.inner, j)
Quadratics.hasRuleFactorization(::ProperOnlyRule) = true
Quadratics.ruleFactorization(rule::ProperOnlyRule, ϑ, σ) =
    ruleFactorization(rule.inner, ϑ, σ)
Quadratics.rulePreconditioner(rule::ProperOnlyRule, ϑ, σ) =
    rulePreconditioner(rule.inner, ϑ, σ)
Adapt.adapt_structure(to, rule::ProperOnlyRule) =
    ProperOnlyRule(adapt(to, rule.inner))
denseRule(rule::ProperOnlyRule, ϑ, W = nothing) = denseRule(rule.inner, ϑ, W)
portMatrix(rule::ProperOnlyRule, j, W = nothing) = portMatrix(rule.inner, j, W)

# A port rule that counts the columns of its products with its ports j ≥ 2
# (`forward`) and with their adjoints (`adjoint`), around another: what the
# products and energies of a quadratic spend on the ports (`portCounts`
# reads them, `resetPortCounts!` zeroes them). Copies and moves share the
# counts.
struct PortCounting{TR} <: PortRule
    inner::TR
    forward::Base.RefValue{Int}
    adjoint::Base.RefValue{Int}
end
PortCounting(rule) = PortCounting(rule, Ref(0), Ref(0))
Quadratics.portCount(rule::PortCounting) = portCount(rule.inner)
function Quadratics.applyPort!(Y, rule::PortCounting, j, X)
    rule.forward[] += size(X, 2)
    return Quadratics.applyPort!(Y, rule.inner, j, X)
end
function Quadratics.applyPortAdjoint!(Y, rule::PortCounting, j, X)
    rule.adjoint[] += size(X, 2)
    return Quadratics.applyPortAdjoint!(Y, rule.inner, j, X)
end
Quadratics.portNormBound(rule::PortCounting, j::Integer) =
    Quadratics.portNormBound(rule.inner, j)
Quadratics.hasRuleFactorization(rule::PortCounting) =
    hasRuleFactorization(rule.inner)
Quadratics.ruleFactorization(rule::PortCounting, ϑ, σ) =
    ruleFactorization(rule.inner, ϑ, σ)
Quadratics.rulePreconditioner(rule::PortCounting, ϑ, σ) =
    rulePreconditioner(rule.inner, ϑ, σ)
Adapt.adapt_structure(to, rule::PortCounting) =
    PortCounting(adapt(to, rule.inner), rule.forward, rule.adjoint)
denseRule(rule::PortCounting, ϑ, W = nothing) = denseRule(rule.inner, ϑ, W)
portMatrix(rule::PortCounting, j, W = nothing) = portMatrix(rule.inner, j, W)
resetPortCounts!(rule::PortCounting) =
    (rule.forward[] = rule.adjoint[] = 0; rule)
portCounts(rule::PortCounting) = (rule.forward[], rule.adjoint[])

# The shapes the coupled methods meet (see ruleQuadratic above).
const RULE_SHAPES = [
    (kind = :operator, n₄ = 0, pairs = false, groups = true),
    (kind = :operator, n₄ = 0, pairs = true, groups = true),
    (kind = :operator, n₄ = 2, pairs = true, groups = true),
    (kind = :ports, n₄ = 0, pairs = true, groups = true),
    (kind = :ports, n₄ = 2, pairs = true, groups = true),
    (kind = :ports, n₄ = 0, pairs = true, groups = false),
    (kind = :operator, n₄ = 0, pairs = true, groups = true,
     ruleCouplings = false)]

# A rule block of m pixels (a DenseRule without a factorization, its spectrum
# of order one) beside two package blocks: block 2 coupled to the rule's
# first pixels at scale κ (not at all for κ = 0), block 3 coupled to
# nothing. The package's lowest diagonal entry, on block 3, lies δ above the
# rule block's own lowest eigenvalue, so that for δ > 0 the bottom
# eigenvector of A is the rule block's and the package's own bottom
# eigenvector, e_n, an eigenvector of A above it.
function ownVectorCase(rng, T; m, κ, δ, preconditioner = :diagonal)
    RealT = real(T)
    n₂, n₃ = 4, 3
    R₀ = randomHermitian(rng, T, m) ./ sqrt(m)
    d₁ = 0.3 .* randn(rng, m)
    λrule = eigmin(Hermitian(ComplexF64.(R₀) + Diagonal(d₁)))
    rule = DenseRule(R₀; factorization = false, preconditioner)
    d₂ = λrule + δ .+ 0.5 .+ rand(rng, n₂)
    d₃ = λrule + δ .+ vcat(0.25 .+ rand(rng, n₃ - 1), 0.0)
    couplings = κ == 0 ? nothing :
                PointwiseCoupling(2, 1, 1:n₂, 1:n₂, κ .* rnd(rng, T, n₂))
    n = m + n₂ + n₃
    return Quadratic{T}(n; b = rnd(rng, T, n), D = RealT.(vcat(d₁, d₂, d₃)),
                        couplings, blockSizes = [m, n₂, n₃],
                        rules = RuleTerm(1, rule, DiagonalParameter(
                            RealT(1), zeros(RealT, m))))
end

# A rule that knows its low modes: R₀ the periodic second difference, whose
# eigenvectors are plane waves. With a negative weight the bottom of R(ϑ),
# for a constant d, is the alternating mode (k = π), which it offers as its
# witness when asked to.
struct CirculantRule <: OperatorRule
    m::Int
    witnesses::Bool
end
function Quadratics.applyOperator!(Y, rule::CirculantRule, X)
    shift = X isa AbstractVector ? 1 : (1, 0)
    Y .= 2 .* X .- circshift(X, shift) .- circshift(X, .-shift)
    return Y
end
Quadratics.operatorNormBound(::CirculantRule) = 4.0
Quadratics.ruleWitnesses(rule::CirculantRule, ϑ, count) =
    rule.witnesses ? reshape([(-1.0)^i for i in 1:rule.m], :, 1) : nothing

# A port rule from products that knows its port's diagonal and column norms:
# its default preconditioner is Jacobi's, on the diagonal of R(ϑ).
struct DiagonalKnowingPortRule{TM} <: PortRule
    L::TM
end
Quadratics.portCount(::DiagonalKnowingPortRule) = 2
Quadratics.applyPort!(Y, rule::DiagonalKnowingPortRule, j, X) =
    multiply!(Y, rule.L, X)
Quadratics.applyPortAdjoint!(Y, rule::DiagonalKnowingPortRule, j, X) =
    multiply!(Y, rule.L', X)
Quadratics.portDiagonal(rule::DiagonalKnowingPortRule, j) = diag(rule.L)
Quadratics.portColumnNorms(rule::DiagonalKnowingPortRule, j) =
    vec(sum(abs2, rule.L; dims = 1))

# The local families of the rule Lagrangians (test_ruleLagrangian.jl, and
# their mixed form in test_mixedRules.jl): constraints, one per pixel, on a
# port rule with the ports I and G₀, q_i(x) = c₀ᵢ + 2 Re(conj(b₀ᵢ)xᵢ) −
# Σⱼₗ conj((Lⱼx)ᵢ) ϑ₀[i, j, l] (Lₗx)ᵢ, as the local energy constraints are.

# The representative for r is Σᵢ rᵢqᵢ: c = Σᵢ rᵢc₀ᵢ, b = r ∘ b₀, and, on the
# rule, the parameter r ∘ ϑ₀ (pixel i's block scaled by rᵢ).
struct LocalRuleUpdate{TC, TB, TP}
    c₀::TC
    b₀::TB
    ϑ₀::TP
end
Adapt.@adapt_structure LocalRuleUpdate
function (u::LocalRuleUpdate)(R::Quadratic, r::AbstractVector)
    R.c = sum(r .* u.c₀)
    R.b .= r .* u.b₀
    only(R.rules).ϑ.blocks .= r .* u.ϑ₀
    return R
end

struct LocalRuleCombine end
function (::LocalRuleCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                              Q::Quadratic)
    T.c = λ * R.c + ν * Q.c
    T.b .= λ .* R.b .+ ν .* Q.b
    combineParameters!(only(T.rules).ϑ, [λ, ν],
                       [only(R.rules).ϑ, only(Q.rules).ϑ])
    return T
end

# The same family with the rule as a factor group: the core holds the
# blocks of r ∘ ϑ₀ on its per-pixel diagonals (on the host).
struct LocalGroupUpdate{TC, TB, TP}
    c₀::TC
    b₀::TB
    ϑ₀::TP
end
function (u::LocalGroupUpdate)(R::Quadratic, r::AbstractVector)
    R.c = sum(r .* u.c₀)
    R.b .= r .* u.b₀
    only(R.lowRank).C .= portCore(r .* u.ϑ₀)
    return R
end

struct LocalGroupCombine end
function (::LocalGroupCombine)(T::Quadratic, λ::Real, R::Quadratic, ν::Real,
                               Q::Quadratic)
    T.c = λ * R.c + ν * Q.c
    T.b .= λ .* R.b .+ ν .* Q.b
    only(T.lowRank).C .= λ .* only(R.lowRank).C .+ ν .* only(Q.lowRank).C
    return T
end

# The point errors of either form, from the ports' values at x and at the
# fields: E[i, 1] = q_i(x), E[i, 1 + k] = −Σⱼₗ conj((Lⱼyₖ)ᵢ) ϑ₀[i, j, l]
# (Lₗyₖ)ᵢ.
struct LocalErrors{TC, TB, TP, TL}
    c₀::TC
    b₀::TB
    ϑ₀::TP
    G₀::TL
end
Adapt.@adapt_structure LocalErrors
function (e::LocalErrors)(E::AbstractMatrix, x::AbstractVector,
                          Y::AbstractMatrix)
    X = similar(Y, eltype(Y), size(Y, 1), 1 + size(Y, 2))
    view(X, :, 1) .= x
    view(X, :, 2:size(X, 2)) .= Y
    ports = (X, multiply(e.G₀, X))
    energies = fill!(similar(E, real(eltype(X)), size(X)...), 0)
    for j in 1:2, l in 1:2
        energies .+= real.(conj.(ports[j]) .* view(e.ϑ₀, :, j, l) .*
                           ports[l])
    end
    view(E, :, 1) .= e.c₀ .+ 2 .* real.(conj.(e.b₀) .* x) .-
                     view(energies, :, 1)
    view(E, :, 2:size(E, 2)) .= .-view(energies, :, 2:size(X, 2))
    return E
end

# The core of a factor group with the per-pixel blocks (m × r × r) on its
# diagonals: U C Uᴴ = Σⱼₗ Lⱼᴴ Diagonal(ϑⱼₗ) Lₗ for U = [L₁ᴴ … L_rᴴ].
function portCore(blocks::AbstractArray)
    host = Array(blocks)
    m, r = size(host, 1), size(host, 2)
    C = zeros(eltype(host), r * m, r * m)
    for j in 1:r, l in 1:r, i in 1:m
        C[(j - 1) * m + i, (l - 1) * m + i] = host[i, j, l]
    end
    return C
end

# One port family: the rule's (`rule = true`) or the factor group's form,
# with its data in T.
function localFamily(rng, T, m, port, G₀; rule, weights)
    RealT = real(T)
    c₀, b₀ = RealT.(randn(rng, m)), rnd(rng, T, m)
    ϑ₀ = randomPortBlocks(rng, T, m, 2)
    r = RealT.(weights)
    errors = LocalErrors(c₀, b₀, ϑ₀, G₀)
    if rule
        R = Quadratic{T}(m; c = sum(r .* c₀), b = r .* b₀,
                         rules = RuleTerm(1, port, PortParameter(r .* ϑ₀)))
        return ConstraintFamily(R, LocalRuleUpdate(c₀, b₀, ϑ₀),
                                LocalRuleCombine(), errors; count = m,
                                label = :equality, into = [1])
    end
    U = hcat(Matrix{T}(I, m, m), Matrix(G₀'))
    R = Quadratic{T}(m; c = sum(r .* c₀), b = r .* b₀,
                     lowRank = LowRank{T}(U, zeros(T, 2m),
                                          portCore(r .* ϑ₀)))
    return ConstraintFamily(R, LocalGroupUpdate(c₀, b₀, ϑ₀),
                            LocalGroupCombine(), errors; count = m,
                            label = :equality, into = [1],
                            fixedColumns = :all)
end

# =============================================================================
# Mixed real and complex quadratics
# =============================================================================

# The independent dense reference of mixed quadratics (mixedReference.jl,
# which uses nothing of the package) and the package's quadratic of its
# data, for test_mixed.jl and the stress campaigns.
include(joinpath(@__DIR__, "mixedReference.jl"))

# Whether the realification R of a mixed quadratic factors its pointwise
# part with phase-normalized pairs: false without such pairs, and where D
# made it take the plain structure. R.pointwise.phases.paired then gives
# the complex coordinates whose pivots the factorization pairs (developer
# notes §11, "Properness is structural"). The package's own predicate,
# `_phaseNormalized`, had no caller but these tests, and was retired on
# 2026-12-21.
phaseNormalized(R) = R.pointwise isa Quadratics.PointwiseStructure &&
                     R.pointwise.phases !== nothing

# The reference's data for a battery in T: Float64 data, or for a wider T
# data with bits beyond Float64's (stored in T, so rounded to it once).
mixedData(rng, T; kwargs...) =
    randomMixedData(rng; T = T == Float64 ? Float64 : BigFloat, kwargs...)

# The package's quadratic of the reference's data (mixedReference.jl), of
# element type T: b per coordinate, or on the rows where the data have
# parts there too (b's rows from the reference's layout, summed in
# BigFloat); the diagonal's parts as OffsetDiagonals, per coordinate or on
# the rows (D and DRows with zero offsets); the groups and couplings as they
# are; each rule a DensePortRule (`factorization`, `preconditioner`; made
# into another by `wrap`) at the PortParameter Θ, with K as its
# ImproperParameter. Without completed squares unless asked, so that the
# stored parts are the data's.
function mixedQuadratic(data, ::Type{T} = Float64;
                        completeSquares = false, factorization = true,
                        preconditioner = :spectral,
                        wrap = identity) where {T}
    L = mixedLayout(data)
    b, bRows = mixedPart(data, :b), mixedPart(data, :bRows)
    if b !== nothing && bRows !== nothing
        rowsB = big.(bRows)
        for (p, rows) in enumerate(L.rows)
            rowsB[rows[1]] += real(big(b[p]))
            length(rows) == 2 && (rowsB[rows[2]] += imag(big(b[p])))
        end
        b = T.(rowsB)
    elseif b === nothing
        b = bRows
    end
    parts = OffsetDiagonal[]
    for (d, count) in ((mixedPart(data, :D), L.N),
                       (mixedPart(data, :DRows), L.nR))
        d === nothing || push!(parts, OffsetDiagonal(d, zeros(count)))
    end
    for part in vcat(something(mixedPart(data, :offsets), []),
                     something(mixedPart(data, :offsetsRows), []))
        push!(parts, OffsetDiagonal(part.d, part.o))
    end
    groups = [LowRank(g.U, something(get(g, :β, nothing),
                                     zeros(eltype(g.U), size(g.U, 2))),
                      g.C; support = g.support)
              for g in vcat(something(mixedPart(data, :groups), []),
                            something(mixedPart(data, :groupsRows), []))]
    couplings = [PointwiseCoupling(x.k, x.l, x.rows, x.cols, x.ξ;
                                   ports = couplingPorts(x))
                 for x in something(mixedPart(data, :couplings), [])]
    rules = map(something(mixedPart(data, :rules), [])) do rule
        S = data.fields[rule.block] == :complex ? Complex{T} : T
        # Real ports on a complex block are a real rule there.
        SL = all(L -> eltype(L) <: Real, rule.L) ? T : S
        port = wrap(DensePortRule((SL.(L) for L in rule.L)...;
                                  factorization, preconditioner))
        ϑ = PortParameter(S.(rule.Θ))
        K = get(rule, :K, nothing)
        RuleTerm(rule.block, port,
                 K === nothing ? ϑ : ImproperParameter(ϑ, Complex{T}.(K)))
    end
    return Quadratic{T}(L.nR; c = data.c, b,
                        D = isempty(parts) ? nothing : parts,
                        lowRank = isempty(groups) ? nothing : groups,
                        couplings = isempty(couplings) ? nothing : couplings,
                        rules = isempty(rules) ? nothing : rules,
                        blockSizes = data.sizes, fields = data.fields,
                        completeSquares)
end

# The complex quadratic of all-complex data in coordinates, of element type
# Complex{T}, as mixedQuadratic builds the mixed one: the oracle whose
# realification that one is.
function complexQuadratic(data, ::Type{T} = Float64; factorization = true,
                          preconditioner = :spectral,
                          wrap = identity) where {T}
    all(==(:complex), data.fields) ||
        throw(ArgumentError("complexQuadratic: data with a real block"))
    for name in (:bRows, :DRows, :offsetsRows, :groupsRows)
        mixedPart(data, name) === nothing ||
            throw(ArgumentError("complexQuadratic: $name is on rows"))
    end
    N = sum(data.sizes)
    parts = OffsetDiagonal[]
    D = mixedPart(data, :D)
    D === nothing || push!(parts, OffsetDiagonal(D, zeros(N)))
    for part in something(mixedPart(data, :offsets), [])
        push!(parts, OffsetDiagonal(part.d, part.o))
    end
    groups = [LowRank(g.U, something(get(g, :β, nothing),
                                     zeros(eltype(g.U), size(g.U, 2))),
                      g.C; support = g.support)
              for g in something(mixedPart(data, :groups), [])]
    couplings = [PointwiseCoupling(x.k, x.l, x.rows, x.cols, x.ξ;
                                   ports = couplingPorts(x))
                 for x in something(mixedPart(data, :couplings), [])]
    rules = map(something(mixedPart(data, :rules), [])) do rule
        get(rule, :K, nothing) === nothing || throw(ArgumentError(
            "complexQuadratic: an improper part is not complex-linear"))
        port = wrap(DensePortRule((Complex{T}.(L) for L in rule.L)...;
                                  factorization, preconditioner))
        RuleTerm(rule.block, port, PortParameter(Complex{T}.(rule.Θ)))
    end
    b = mixedPart(data, :b)
    return Quadratic{Complex{T}}(N; c = data.c,
                                 b = b === nothing ? nothing : b,
                                 D = isempty(parts) ? nothing : parts,
                                 lowRank = isempty(groups) ? nothing : groups,
                                 couplings = isempty(couplings) ? nothing :
                                             couplings,
                                 rules = isempty(rules) ? nothing : rules,
                                 blockSizes = data.sizes,
                                 completeSquares = false)
end

# The reference's data (mixedReference.jl) of a mixed quadratic's stored
# parts, read on the host as they are stored: c, b and the diagonal on the
# rows, the complex groups on their supports' coordinates and the real ones
# on their rows, the couplings on coordinates; `denseMixed` of it is the
# quadratic's realified homogeneous matrix built from its parts by loops,
# with the magnitudes of each entry's terms (the lifted families of complex
# data and their slots, test_lifted.jl and test_stress.jl).
function mixedDataOf(q)
    qc = adapt(Array, q)
    (Quadratics.isMixed(qc) && qc.offsets === nothing &&
     qc.rules === nothing) ||
        throw(ArgumentError("mixedDataOf: a mixed quadratic without " *
                            "offsets or rules"))
    layout = qc.layout
    groups, groupsRows = [], []
    for g in something(qc.lowRank, [])
        push!(eltype(g) <: Complex ? groups : groupsRows,
              (U = g.U, β = g.β, C = g.C, support = g.support))
    end
    couplings = [(k = x.k, l = x.l, rows = x.rows, cols = x.cols, ξ = x.ξ,
                  ports = x.ports) for x in something(qc.couplings, [])]
    return (sizes = [Quadratics.blockSize(layout, k)
                     for k in 1:blockCount(layout)],
            fields = layout.fields, c = qc.c, bRows = qc.b,
            DRows = qc.D === nothing ? nothing : qc.D.diag, groups,
            groupsRows, couplings)
end

# =============================================================================
# Lifted copies: the dense references
# =============================================================================

# The helpers of the lifted families' tests (test_lifted.jl and
# test_ruleFamily.jl): a lifted family's column maps, weighted and placed
# dense constraints, and what a Lagrangian gives of a family, densely.

# The map H from a lifted family's homogeneous variable, (1, x, y, (y′)) on
# N rows, to a homogeneous column of the structure: the point's, (1, x_F)
# with x_F the structure's blocks of x (rows `at`), or the column of field
# `field` along w, (wᵀx, the field's blocks).
function columnMap(n, m, nx, N, at; w = nothing, field = 0)
    H = zeros(BigFloat, 1 + m * n, 1 + N)
    if w === nothing
        H[1, 1] = 1
        for k in 1:m, i in 1:n
            H[1 + (k-1)*n + i, 1 + at[k][i]] = 1
        end
    else
        H[1, 2:1+nx] .= w
        for k in 1:m, i in 1:n
            H[1 + (k-1)*n + i, 1 + nx + ((field-1)*m + k - 1)*n + i] = 1
        end
    end
    return H
end

# Σᵢ rᵢ times dense constraints, and the magnitudes of the sum's terms.
weighted(dense, r) = (sum(big(r[i]) .* dense[i][1] for i in eachindex(r)),
                      sum(abs(big(r[i])) .* dense[i][2] for i in eachindex(r)))

# The dense constraints of a family placed on a Lagrangian's variable: the
# family's blocks `into` of `layout`.
function placedConstraints(dense, layout, into)
    N = sum(layout.sizes)
    rows = reduce(vcat, [collect(blockRange(layout, b)) for b in into])
    index = [1; 1 .+ rows]
    return map(dense) do (P, M)
        Q, terms = zeros(eltype(P), N + 1, N + 1), zeros(BigFloat, N + 1, N + 1)
        Q[index, index] .= P
        terms[index, index] .= M
        (Q, terms)
    end
end

# Everything a Lagrangian gives of a family at the factor [x Y] and along
# the motion Z, from the family's dense constraints on the Lagrangian's
# variable: the point errors, the pairings, the largest cross pairings,
# the derivative along Z and the gradients' norms, each with the magnitudes
# of its terms.
function denseOperations(constraints, x, Y, Z)
    K = size(Y, 2)
    W = eltype(x) <: Complex || eltype(Y) <: Complex ? Complex{BigFloat} :
                                                         BigFloat
    Ẑ = [one(W) zeros(W, 1, K); W.(x) W.(Y)]
    Zb = W.(Z)
    count = length(constraints)
    P, Pterms = zeros(BigFloat, count, 1 + K, 1 + K),
                zeros(BigFloat, count, 1 + K, 1 + K)
    dE, dEterms, N, Nterms = (zeros(BigFloat, count, 1 + K) for _ in 1:4)
    for (i, (Q, M)) in enumerate(constraints)
        P[i, :, :] .= real.(Ẑ' * Q * Ẑ)
        Pterms[i, :, :] .= abs.(Ẑ)' * M * abs.(Ẑ)
        g, gTerms = (Q * Ẑ)[2:end, :], (M * abs.(Ẑ))[2:end, :]
        for k in 1:1+K
            dE[i, k] = 2 * real(dot(g[:, k], Zb[:, k]))
            dEterms[i, k] = 2 * dot(gTerms[:, k], abs.(Zb[:, k]))
            N[i, k] = sum(abs2, g[:, k])
            Nterms[i, k] = sum(abs2, gTerms[:, k])
        end
    end
    return (; P, Pterms, dE, dEterms, N, Nterms)
end

# A caller's own structure that holds a family's point errors and nothing
# else of it (`_OwnFunctions`): what the operations' kernels take for a
# structure without closed forms, so that they go by the polarization of
# the errors.
errorsAlone(family) = Quadratics._OwnFunctions(
    nothing, nothing, (E, x, Y) -> family.errors!(E, x, Y), nothing, nothing,
    nothing, nothing)
