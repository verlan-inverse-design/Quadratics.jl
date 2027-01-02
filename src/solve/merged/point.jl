# The merged solve: the point at a diagonal, its small system and its guard.

# The point of a setup at the diagonal d and the core and force W, f on the
# setup's columns (`_factorCore`); or :unsupported (no positive entry in the
# diagonal), :dense (more than `most` rows would be raised: half of them,
# and `_GUARD_LIMITS.raised` at the most, unless the caller says otherwise,
# as `_mergedPoint` does by its method's `raisedRows`; counted before a Gram
# matrix is made of them and inside each sweep, so that what a point costs
# is what its limit allows), or :singular
# (the columns' factor at the diagonal, where the Gram matrix's Cholesky
# factorization gave none, has a zero on its diagonal: the columns are
# dependent there to the working precision).
# `amplification`: the bound τ; `from`: the point before it on the same
# setup, whose raised rows start raised here where they still are far above
# their entries. Rows are raised and the factor is made again
# `_GUARD_LIMITS.sweeps` times at the most. The diagonal and what is made of
# it stay over the rows, where the
# setup's arrays are: each step of the guard is a pass or a sum there, and
# only the rows that it reads or raises come to the host.
function _factoredPoint(setup::_ColumnFactor{T, RealT, TW},
                        d::AbstractVector{RealT}, W::Matrix{TW}, f::Vector{TW};
                        amplification::Real = 16,
                        from = nothing, form = nothing, pointwise = nothing,
                        most::Integer = min(length(d) ÷ 2,
                                            _GUARD_LIMITS.raised)
                        )::Union{Symbol, _FactoredPoint} where {T, RealT, TW}
    d = _movedTo(setup.QE, d)
    any(>(0), d) || return :unsupported
    # An entry that is not positive starts at the largest, and so does one
    # that is not told from zero before anything is factored (`_drowningRows`):
    # the sweeps raise it further where the columns hold its row by more.
    largest = maximum(d)
    d̂ = ifelse.(d .<= 0, largest, d)
    _writeEntries!(d̂, _drowningRows(setup, d), largest)
    if from isa _FactoredPoint && (from.setup === setup ||
                                (setup.base !== nothing &&
                                 from.setup.base === setup.base))
        rows = from.raised
        own, before = _entriesAt(d, rows), _entriesAt(from.d̂, rows)
        still = [own[a] <= 0 || before[a] > 4 * own[a]
                 for a in eachindex(rows)]
        _writeEntries!(d̂, rows[still], before[still])
    end
    count(d̂ .!= d) > most && return :dense
    grams, swept, rung = 0, 0, :held
    small, left, tied = nothing, one(RealT), one(RealT)
    (; sweeps) = _GUARD_LIMITS
    while true
        TD, rung = _pointGram(setup, d̂)
        grams += 1
        # (A factor that has lost a column at this diagonal: nothing is
        # solved through it, and its triangular solves would throw.)
        all(t -> isfinite(t) && !iszero(t), diag(TD)) || return :singular
        small = _smallSystem(TD, setup, W)
        reading = _guardReading(setup, small, d̂; amplification)
        left, tied = reading.left, reading.tied
        swept == sweeps && break
        higher = reading.quiet ? nothing :
                 _raisedDiagonal(setup, small, d̂, reading; amplification,
                                 level = largest,
                                 final = swept == sweeps - 1, most)
        higher === nothing && break
        higher === :dense && return :dense
        d̂ = higher
        count(d̂ .!= d) > most && return :dense
        swept += 1
    end
    raised = _hostIndices(d̂ .!= d)
    length(raised) > most && return :dense
    correction = isempty(raised) ? nothing :
                 _raisedCorrection(setup, d, d̂, raised, small)
    done = (; grams, sweeps = swept, raised = length(raised), left, tied,
            factor = rung, setup = setup.rung)
    return _FactoredPoint{T, RealT, TW}(setup, d, d̂, raised, small, f,
                                        correction, form, pointwise, done)
end

# A point of its parts' types.
function _FactoredPoint{T, RealT, TW}(
        setup::_ColumnFactor{T, RealT, TW}, d::AbstractVector{RealT},
        d̂::AbstractVector{RealT}, raised, small, f, correction, form,
        pointwise, done)::_FactoredPoint{T, RealT, TW} where {T, RealT, TW}
    return _FactoredPoint{T, RealT, TW, typeof(setup), typeof(d),
                          typeof(correction), typeof(pointwise)}(
        setup, d, d̂, raised, small, f, correction, form, pointwise, done)
end

# N = Q_EᴴD̂⁻¹Q_E, one Gram matrix over the rows, and its Cholesky factor
# T_D (N = T_DᴴT_D), with the rung that made it. Where N is not positive
# definite in the working precision the factor is made at the point, of
# D̂^(-1/2)Q_E, by the column factor's rungs (`_factorOf`).
function _pointGram(setup::_ColumnFactor{T, RealT}, d̂::AbstractVector{RealT}
                    )::Tuple where {T, RealT}
    QE = setup.QE
    roots = sqrt.(d̂)
    if isempty(setup.parts)
        N = _weightedColumnsGram(QE, d̂, roots)
    else
        # (Columns in parts that share no row: the Gram matrix part by
        # part, each over its own rows.)
        N = zeros(T, size(QE, 2), size(QE, 2))
        for (rows, columns) in setup.parts
            there = _indexSet(QE, rows)
            N[columns, columns] .= _weightedColumnsGram(
                QE[there, _indexSet(QE, columns)], d̂[there],
                roots[there])
        end
    end
    TD, definite = _upperCholesky(N)
    definite && return TD, :held
    _, TD, rung = _factorOf(QE ./ roots)
    size(TD, 1) == size(TD, 2) ||
        error("the factor at the point has fewer rows than columns")
    return TD, rung
end

# The small system of a point: fl(I + Ŝ) of the columns' block, factored in
# the working precision, by Cholesky where it is positive definite and by
# LU otherwise, the factorization kept for the point's solves.
function _smallSystem(TD::Matrix{T}, setup::_ColumnFactor{T, RealT, TW},
                      W::Matrix{TW})::_SmallSystem{T, TW} where {T, RealT, TW}
    p, k = setup.p, size(TD, 1)
    lo = p+1:k
    T̂ = multiply(TD[lo, lo], setup.TE[lo, lo])
    Ŝ = multiply(multiply(T̂, T.(W)), T̂')
    M = Matrix{T}(I, k - p, k - p) .+ (Ŝ .+ Ŝ') ./ 2
    R, definite = _upperCholesky(M)
    return _SmallSystem{T, TW}(p, TD, Matrix(TD'), setup.TE,
                               Matrix(setup.TE'), W,
                               definite ? R : factorLU(M), definite, nothing,
                               0, 0, _smallWords(T, TW, k))
end

# The arrays that a small system of order k forms its products in the wide
# type in (`_smallTimes`): in double precision the kernel's three words and
# a column of the wide type; nothing for another type.
_smallWords(::Type, ::Type, k::Int)::Nothing = nothing
(_smallWords(::Type{Float64}, ::Type{Twice64}, k::Int
             )::Tuple{Matrix{Float64}, Matrix{Float64}, Matrix{Float64},
                      Matrix{Twice64}}) =
    (zeros(k, 1), zeros(k, 1), zeros(k, 1), zeros(Twice64, k, 1))

# A small system for a task of its own (`_pointRounds`): the same matrices
# and factorization, with counts from zero, the factorization in the wide
# type that there is so far, and its own arrays for its products; and a
# task's counts added to the system that it was made of, with that
# factorization where the task made it (it is the system's own, whichever
# task makes it).
(_slotSystem(small::_SmallSystem{T, TW})::_SmallSystem{T, TW}) where {T, TW} =
    _SmallSystem{T, TW}(small.p, small.TD, small.TDt, small.TE, small.TEt,
                        small.W, small.F, small.definite, small.wide, 0, 0,
                        _smallWords(T, TW, size(small.TD, 1)))
function _addCounts!(small::_SmallSystem, task::_SmallSystem)::Nothing
    small.steps += task.steps
    small.widened += task.widened
    small.wide === nothing && (small.wide = task.wide)
    return nothing
end

# The Cholesky factor R of a Hermitian matrix, A = RᴴR with R upper
# triangular, and whether A is positive definite to the working precision
# (the factor is not to be read where it is not); of no column, the matrix
# itself.
function _upperCholesky(A::Matrix{T})::Tuple{Matrix{T}, Bool} where {T}
    isempty(A) && return A, true
    R, definite = factorCholesky(A; upper = true)
    return R, definite
end

# F⁻¹B for the factorization of fl(I + Ŝ) in the working precision (of
# fl(A) for the dense point's system).
function _smallFactorSolve(small::_RefinedSystem{T}, B::AbstractVecOrMat{T}
                           )::AbstractVecOrMat{T} where {T}
    isempty(B) && return copy(B)
    small.definite || return _luSolution(small.F, B)
    return solveTriangular(
        small.F, solveTriangular(small.F, B; upper = true, adjoint = true);
        upper = true)
end

# A⁻¹B by a kept LU factorization, and not finite where the factorization
# broke down or the solution is not finite: the interface throws there, and
# the points decline by what is not finite.
function _luSolution(F::LUFactorization, B::AbstractVecOrMat
                     )::AbstractVecOrMat
    try
        return solveLU(F, B)
    catch err
        err isa SingularException || rethrow()
        return fill!(similar(B, eltype(F.factors)), NaN)
    end
end

# My in the wide type for one of the small system's factors M, of the
# working precision, and y in the wide type: the package's product of the
# two (`_wideTimes`). In double precision the kernel's sums are taken on
# the system's own words and rounded into the result as `_addTwiceTimes!`
# rounds them, so that a product makes one array, its result, where it
# made seven; the result is `_wideTimes`' to the bit. (A solve at a point
# takes about ten of these products, and at a few columns they were most
# of its time.)
function _smallTimes(small::_SmallSystem{T, TW}, M::Matrix{T},
                     y::AbstractVector{TW})::Vector{TW} where {T, TW}
    words = small.words
    (words === nothing || isempty(M)) && return vec(_wideTimes(M, y))
    high, low, rest, column = words
    size(M) == (length(column), length(y)) == (length(y), length(y)) ||
        throw(DimensionMismatch("the sizes of a product differ"))
    copyto!(column, y)
    fill!(high, 0)
    fill!(low, 0)
    fill!(rest, 0)
    _addTwiceRows!(high, low, rest, M, column, 1:size(M, 1))
    return [TW(high[i]) + low[i] + rest[i] for i in 1:size(M, 1)]
end

# T̂y = T_D(T_E y) and T̂ᴴy for y in the wide type: the two factors one
# after the other, so that their product is not rounded.
(_ontoFactors(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
              )::Vector{TW}) where {T, TW} =
    _smallTimes(small, small.TD, _smallTimes(small, small.TE, y))
(_backFactors(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
              )::Vector{TW}) where {T, TW} =
    _smallTimes(small, small.TEt, _smallTimes(small, small.TDt, y))

# T̂₂₂y and T̂₂₂ᴴy for y on the columns' block, and (I + Ŝ)y there, by
# products in the wide type: Ŝ is not formed. (The factors are upper
# triangular, so T̂₂₂y is the block of T̂y for y zero on the equalities'
# columns, and T̂₂₂ᴴy that of T̂ᴴy.)
function _onto22(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
                 )::Vector{TW} where {T, TW}
    p = small.p
    p == 0 && return _ontoFactors(small, y)
    return _ontoFactors(small, [zeros(TW, p); y])[p+1:end]
end
function _back22(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
                 )::Vector{TW} where {T, TW}
    p = small.p
    p == 0 && return _backFactors(small, y)
    return _backFactors(small, [zeros(TW, p); y])[p+1:end]
end
(_timesSmall(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
             )::Vector{TW}) where {T, TW} =
    y .+ _onto22(small, multiply(small.W, _back22(small, y)))

# I + Ŝ in the wide type, formed by two congruences there
# (`_wideCongruence`: the package's kernel for products in twice the
# precision).
function _wideSystem(small::_SmallSystem{T, TW})::Matrix{TW} where {T, TW}
    lo = small.p+1:size(small.TD, 1)
    onE = _wideCongruence(small.TE[lo, lo], small.W)
    return Matrix{TW}(I, length(lo), length(lo)) .+
           _wideCongruence(small.TD[lo, lo], onE)
end

# z with (I + Ŝ)z = v in the wide type, by three rungs on the point's
# factorization, each taken where the one before does not settle:
# refinement on Cholesky's factors, the residuals by products in the wide
# type (`_refinedSmall`), until a step no longer changes z rounded to the
# working precision, or, `tight`, to 2^10 roundings of the wide type (what the
# raised rows' small matrices are formed from); GMRES with the factorization
# as its preconditioner (`_smallGMRES`) where the refinement does not settle or
# the system is indefinite; and I + Ŝ formed and factored in the wide type,
# once a point, where neither settles, and for a `tight` solve that the
# refinement does not reach. The dense point's system NᴴAN is solved in the
# same way (`_RefinedSystem`).
function _solveSmall!(small::_RefinedSystem{T, TW}, v::AbstractVector{TW};
                      tight::Bool = false)::Vector{TW} where {T, TW}
    isempty(v) && return Vector(v)
    product(y::Vector{TW})::Vector{TW} = _timesSmall(small, y)
    solve(y::Vector{T})::Vector{T} = _smallFactorSolve(small, y)
    if small.definite
        to = tight ? 2.0^10 * Float64(eps(real(TW))) : _unitRoundoff(T) / 2
        z, steps, converged = _refinedSmall(product, solve, Vector(v), T; to)
        small.steps += steps
        converged && return z
    end
    if !tight && (small.definite || small.F.info == 0)
        z, steps, converged = _smallGMRES(product, y -> TW.(solve(T.(y))),
                                          Vector(v), _SMALL_LIMITS.gmresSteps)
        small.steps += steps
        converged && return z
    end
    small.wide === nothing && (small.wide = factorLU(_wideSystem(small)))
    small.widened += 1
    return _luSolution(small.wide, Vector(v))
end

# The coordinates z of a solve, x = D̂⁻¹(rhs + Q_E T_D⁻¹z), from
# γ = Q_EᴴD̂⁻¹rhs in the wide type: the equalities' are prescribed,
# z₁ = −T̂₁₁⁻ᴴ(c + g_F) with g = T_Eᴴγ the columns' arguments at D̂⁻¹rhs and
# c the equalities' offsets (nothing for none: a direction of their
# subspace), and the columns' from the small system,
# (I + Ŝ)z₂ = −T̂₂₂(W(g_U + T̂₁₂ᴴz₁) + force).
function _pointCoordinates(small::_SmallSystem{T, TW}, γ::AbstractVector{TW},
                           force::Union{Nothing, AbstractVector{TW}},
                           offsets::Union{Nothing, AbstractVector{TW}};
                           tight::Bool = false)::Vector{TW} where {T, TW}
    p, k = small.p, length(γ)
    lo = p+1:k
    g = _smallTimes(small, small.TEt, γ)
    z = zeros(TW, k)
    along = g[lo]
    if p > 0
        c = offsets === nothing ? g[1:p] : g[1:p] .+ offsets
        z[1:p] .= .-solveTriangular(
            small.TD[1:p, 1:p],
            solveTriangular(small.TE[1:p, 1:p], c; upper = true,
                            adjoint = true); upper = true, adjoint = true)
        along .+= _backFactors(small, z)[lo]
    end
    forces = multiply(small.W, along)
    force === nothing || (forces .+= force)
    z[lo] .= _solveSmall!(small, .-_onto22(small, forces); tight)
    return z
end

# The limits of the small system's iterations, and where their numbers come
# from.
#   refinementSteps: plain refinement took one or two steps on every positive
#     definite system measured (3954 programs: developer notes §6, "The
#     merged solve"); ten leaves room and bounds the work.
#   contraction: a step that is not at most half the one before it is not
#     converging (refinement's errors fall by a constant factor a step where
#     it converges; half allows for rounding near the end).
#   gmresSteps: GMRES took at most 39 steps on the indefinite systems measured
#     (486 programs); 60 leaves room.
const _SMALL_LIMITS = (; refinementSteps = 10, contraction = 0.5,
                       gmresSteps = 60)

# Plain refinement z ← z + F⁻¹(v − (I + SK)z), the residuals in the wide
# type: converged when a step is at most a quarter of the working
# precision's ulp of ‖z‖ (u/2 relative: the step no longer changes z rounded
# to the working precision); abandoned where a step is not at most
# `contraction` times the one before it, or after `refinementSteps`. `to`:
# the size of a step relative to ‖z‖ at which it has converged, for a z
# wanted to more than the working precision (the small matrices of the
# raised rows). `solve`: F⁻¹ on a vector of the working precision.
function _refinedSmall(times::Function, solve::Function, v::Vector{TW},
                       ::Type{T}; to::Float64 = _unitRoundoff(T) / 2
                       )::Tuple where {T, TW}
    z = TW.(solve(T.(v)))
    previous = Inf
    for step in 1:_SMALL_LIMITS.refinementSteps
        δ = solve(T.(v .- times(z)))
        z .+= TW.(δ)
        ν = Float64(norm(δ))
        ν <= to * Float64(norm(z)) && return z, step, true
        ν <= _SMALL_LIMITS.contraction * previous || return z, step, false
        previous = ν
    end
    return z, _SMALL_LIMITS.refinementSteps, false
end

# GMRES on Az = v from zero, in the type of v, preconditioned on the right by
# P, Arnoldi by modified Gram–Schmidt: converged when the least-squares
# residual is at most 4 eps of the wide type times ‖v‖ (the wide solve's own
# level: four roundings), at most `steps` steps. Returns (z, steps,
# converged).
function _smallGMRES(A::Function, P::Function, v::Vector{TW},
                     steps::Integer)::Tuple where {TW}
    β = norm(v)
    iszero(β) && return zero(v), 0, true
    V = [v ./ β]
    Z = Vector{TW}[]
    H = zeros(TW, steps + 1, steps)
    for j in 1:steps
        push!(Z, P(V[j]))
        w = A(Z[j])
        for i in 1:j
            H[i, j] = dot(V[i], w)
            w = w .- H[i, j] .* V[i]
        end
        H[j+1, j] = norm(w)
        e = [β; zeros(TW, j)]
        y = _leastSquares(H[1:j+1, 1:j], e)
        y === nothing && return zero(v), j, false
        residual = norm(multiply(H[1:j+1, 1:j], y) .- e)
        if residual <= 4 * eps(real(TW)) * β || iszero(H[j+1, j])
            return sum(y[i] .* Z[i] for i in 1:j), j, true
        end
        j == steps && return sum(y[i] .* Z[i] for i in 1:j), j, false
        push!(V, w ./ H[j+1, j])
    end
    return zero(v), steps, false
end

# The least-squares solution of Hy = e for H of more rows than columns, by
# the interface's QR factorization; nothing where H's columns are dependent
# to a zero on R's diagonal.
function _leastSquares(H::Matrix{TW}, e::Vector{TW}
                       )::Union{Nothing, Vector{TW}} where {TW}
    Q, R = columnQR(H)
    any(iszero, diag(R)) && return nothing
    return solveTriangular(R, multiply(Q', e); upper = true)
end

# S = T̂WT̂ᴴ in the wide type: by the package's kernel for products of the
# working precision with twice it (`_addTwiceTimes!`, three-word sums) where
# it has one for these types, Y = T̂W and S = (T̂Yᴴ)ᴴ, and generic
# arithmetic otherwise.
function _wideCongruence(T̂::Matrix{T}, W::Matrix{TW})::Matrix{TW} where {T, TW}
    Y = _wideTimes(T̂, W)
    S = Matrix(_wideTimes(T̂, Matrix(Y'))')
    return (S .+ S') ./ 2
end

# The rows whose terms in the Gram matrix would leave the other rows' below
# their rounding: with wᵢ = ‖q_Eᵢ‖²/dᵢ the size of row i's term, the row of
# the largest wᵢ where 8kε wᵢ is the sum of all the others or more, and
# then the largest of those left, as long as that holds. What N would keep
# of the other rows is then rounding, whatever holds the row: its entry is
# not told from zero, and no reading at that entry can say otherwise.
# (Two passes over the weights where no row is found, which is the rule.)
function _drowningRows(setup::_ColumnFactor{T, RealT}, d::AbstractVector{RealT}
                       )::Vector{Int} where {T, RealT}
    w = ifelse.(d .> 0, setup.leverage ./ d, zero(RealT))
    found = Int[]
    while true
        wᵢ, i = findmax(w)
        _writeEntries!(w, [i], zero(RealT))
        rest = sum(w)
        (wᵢ > 0 && (!isfinite(wᵢ) ||
                    (rest > 0 && 8 * size(setup.QE, 2) * eps(RealT) * wᵢ >=
                                 rest))) || break
        push!(found, i)
    end
    return found
end

# What the point's small system holds of the held factor's coordinates:
# H = T_D⁻¹ P T_D⁻ᴴ, P = diag(I, (I + Ŝ)⁻¹Ŝ), in the working precision, with
# which the inverse on the equalities' subspace is D̂⁻¹ − D̂⁻¹Q_E H Q_EᴴD̂⁻¹;
# and (I + Ŝ)⁻¹, the part of the columns' coordinates that the cores leave
# soft. H is for its norm alone (`_amplified`): its entries are right to
# ε‖T_D⁻¹‖² and no better, which a row's 1/d̂ᵢ multiplies.
function _heldAgainst(small::_SmallSystem{T})::Tuple where {T}
    p, k = small.p, size(small.TD, 1)
    k == 0 && return zeros(T, 0, 0), zeros(T, 0, 0)
    soft = _smallFactorSolve(small, Matrix{T}(I, k - p, k - p))
    P = Matrix{T}(I, k, k)
    P[p+1:k, p+1:k] .= I - soft                   # (I + Ŝ)⁻¹Ŝ
    X = solveTriangular(small.TD, P; upper = true)
    H = Matrix(solveTriangular(small.TD, Matrix(X'); upper = true)')
    return (H .+ H') ./ 2, soft
end

# The rows `rows` in the point's factor, and what the point leaves of each:
# with x̃ᵢ = q_Eᵢ/√d̂ᵢ and vᵢ = T_D⁻ᴴx̃ᵢ, the row of Q̂ = D̂^(-1/2)Q_E T_D⁻¹
# (‖vᵢ‖² ≤ 1: its leverage at the point),
#
#     d̂ᵢ(Â⁻¹)ᵢᵢ = 1 − vᵢᴴPvᵢ = (1 − ‖vᵢ‖²) + vᵢ,loᴴ(I + Ŝ)⁻¹vᵢ,lo,
#
# the reciprocal of the row's amplification as two parts: what the other
# rows leave of it, and what the cores leave soft. A triangular solve of a
# vector no longer than one, where x̃ᵢᴴHx̃ᵢ with H formed loses ε‖T_D⁻¹‖²/d̂ᵢ
# of a difference from one: the reading is right to a few k of ε, however
# small the row's entry is beside what holds it. The equalities' part of the
# hold is the head of vᵢ alone (T_D is triangular, the equalities' columns
# first): 1 − ‖vᵢ,hi‖² is what they leave of the row, the reading with the
# cores taken out. Returns V (k × the rows), the readings, and what the
# equalities leave of each row.
function _leftOf(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                 soft::Matrix{T}, d̂::AbstractVector{RealT}, rows::Vector{Int}
                 )::Tuple where {T, RealT}
    X = Matrix(_gatheredRows(setup.QE, rows)') ./
        transpose(sqrt.(_entriesAt(d̂, rows)))
    V = solveTriangular(small.TD, X; upper = true, adjoint = true)
    p = small.p
    Vlo = V[p+1:end, :]
    left = (1 .- vec(sum(abs2, V; dims = 1))) .+
           real.(vec(sum(conj.(Vlo) .* multiply(soft, Vlo); dims = 1)))
    open = 1 .- vec(sum(abs2, V[1:p, :]; dims = 1))
    return V, left, open
end

# What dividing each row by its d̂ᵢ amplifies, with its sign:
# ρᵢ = 1/(d̂ᵢ(Â⁻¹)ᵢᵢ) = 1/(1 − λᵢ), λᵢ = x̃ᵢᴴHx̃ᵢ, in the working precision:
# (Â⁻¹)ᵢᵢ = 1/(d̂ᵢ + sᵢ) with sᵢ what the columns hold the row by beside its
# entry, so that ρᵢ = 1 + sᵢ/d̂ᵢ, negative where cores of negative sign hold
# it by more than the entry. A row with ‖q_Eᵢ‖²‖H‖/d̂ᵢ ≤ 1/2 is amplified by
# two at the most and has that bound for its reading: its leverage in the
# held factor against the point's small matrix, one comparison a row (‖H‖
# by its largest column sum). The others are few, and are read (`_leftOf`).
# `tie`: the norm of the equalities' own matrix (`_tieNorm`), by which a row
# that they alone hold by half or more is read too.
# Returns ρ, which rows were read, their readings 1 − λᵢ, and what the
# equalities leave of each (one for the rows that are not read).
function _amplified(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                    soft::Matrix{T}, d̂::AbstractVector{RealT}, H::Matrix{T},
                    tie::Real = 0)::Tuple where {T, RealT}
    share = setup.leverage .* opnorm(H, 1) ./ d̂
    ρ = 1 ./ (1 .- min.(share, RealT(1) / 2))
    read = share .> RealT(1) / 2
    iszero(tie) ||
        (read = read .| (setup.leverage .* RealT(tie) ./ d̂ .> RealT(1) / 2))
    left, open = fill!(similar(d̂), 1), fill!(similar(d̂), 1)
    rows = _hostIndices(read)
    if !isempty(rows)
        _, readings, opens = _leftOf(setup, small, soft, d̂, rows)
        _writeEntries!(left, rows, readings)
        _writeEntries!(open, rows, opens)
        _writeEntries!(ρ, rows, inv.(readings))
    end
    return ρ, read, left, open
end

# What the guard reads at a point's factorization, row by row: ρ, the rows
# read with their readings (`_amplified`), and the hold in its two parts.
# The cores hold a row by a stiffness, which a raised entry shares the
# row's response with. The equalities hold it by prescription: their
# coordinates are given, not solved for, and the rows that they tie share
# one response whatever their entries (over the rows of a tie, what the
# equalities leave of each sums to the directions that they leave the tie:
# twelve rows tied to one direction are each amplified twelvefold where
# their entries are equal, and by more where they are not), so that a raise
# against them lends one row the others' hold and raises theirs in turn,
# without an end; and a row that they pin has no response at any entry. So
# the bound is on what the cores amplify of what the equalities leave of a
# row,
#
#     ρᵢ(1 − ‖vᵢ,hi‖²) = (1 − ‖vᵢ,hi‖²)/(1 − λᵢ),
#
# (`cores`), and the equalities' own part 1/(1 − ‖vᵢ,hi‖²) (`ties`) is
# raised against only to bring a row level with the others
# (`_raisedDiagonal`). `theirs`: the rows that the equalities hold beyond
# reading, which have neither part: the equalities' own rows, pinned to the
# reading's rounding. They are the rows of which the equalities leave no
# more than the bound's worth of that rounding (`_unread`, `amplification`
# times over, and half the reading's digits at the most): what the cores
# hold of so little is not read either, and would pass for a hold beyond
# every bound. `lost`: the other rows without a reading, which the cores
# hold beyond it, by more than the bound then. `left`, `tied`: the largest
# of each part over the rows that have one.
function _guardReading(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                       d̂::AbstractVector{RealT}; amplification::Real = 16
                       )::NamedTuple where {T, RealT}
    H, soft = _heldAgainst(small)
    tie = _tieNorm(small)
    # (`quiet`: no row is read, which is the rule. Every row is then
    # amplified by two at the most and by its bound, the equalities leave
    # all of each, and the largest of the bounds is that of the largest
    # share: one pass over the rows that forms no array, where the
    # readings are a dozen. Nothing is raised from such a reading under a
    # bound of two or more.)
    share = _largestShare(setup, d̂, opnorm(H, 1))
    if amplification >= 2 && share <= RealT(1) / 2 &&
       (iszero(tie) || _largestShare(setup, d̂, RealT(tie)) <= RealT(1) / 2)
        return (; soft, quiet = true,
                left = 1 / (1 - min(share, RealT(1) / 2)), tied = one(RealT))
    end
    ρ, read, left, open = _amplified(setup, small, soft, d̂, H, tie)
    rounding = 8 * size(setup.QE, 2) * eps(RealT)
    theirs = _unread(setup, read, open,
                     min(amplification, 1 / sqrt(rounding)))
    lost = _unread(setup, read, left) .& .!theirs
    ties = ifelse.(theirs, one(RealT), inv.(open))
    cores = ifelse.(theirs, one(RealT), ρ .* open)
    return (; soft, quiet = false, ρ, read, readings = left, open, theirs,
            lost, ties, cores, left = maximum(abs, cores),
            tied = maximum(ties))
end

# The largest over the rows of ‖q_Eᵢ‖² · by / d̂ᵢ, a row's leverage in the
# held factor against a small matrix's norm (`_amplified`'s `share`, each
# row's as it is computed there), on the host: a reduction of the
# broadcast, on a device too (`_columnMaxima`, of the two vectors as one
# column each: on a device it reduces along a first dimension).
(_largestShare(setup::_ColumnFactor{T, RealT}, d̂::AbstractVector{RealT},
               by::RealT)::RealT) where {T, RealT} =
    only(_onHost(_columnMaxima((ℓ, d) -> ℓ * by / d,
                               _asMatrix(setup.leverage), _asMatrix(d̂))))

# The norm of H with the cores taken out, P = diag(I, 0): its one block
# that is not zero is N₁₁⁻¹ = T₁₁⁻¹T₁₁⁻ᴴ, of the equalities' columns (T_D's
# leading block), by its largest column sum; zero without equalities.
function _tieNorm(small::_SmallSystem{T})::Real where {T}
    p = small.p
    p == 0 && return zero(real(T))
    E = solveTriangular(small.TD[1:p, 1:p], Matrix{T}(I, p, p);
                        upper = true)
    return opnorm(multiply(E, Matrix(E')), 1)
end

# The rows whose reading does not tell the entry from zero: 1 − λᵢ within
# 8k roundings of zero, which is what the reading's difference from one is
# right to (three bits of it at the least otherwise), the row held by more
# than about 1/(8kε) times its entry. What such a row is amplified by is
# not read, only that it is beyond every bound. `within`: that many times
# the rounding.
(_unread(setup::_ColumnFactor{T, RealT}, read::AbstractVector{Bool},
         left::AbstractVector{RealT}, within::Real = 1
         )::AbstractVector{Bool}) where {T, RealT} =
    read .& (abs.(left) .<=
             RealT(within) * 8 * size(setup.QE, 2) * eps(RealT))

# By how much the entry of a row amplified by ρ is raised: to what the
# columns hold the row by, sᵢ = d̂ᵢ(ρ − 1), where that is positive, at which
# the row is amplified by two; to half of it where it is negative, at which
# the entry and the hold leave half the hold between them, amplified by one.
# (Raised to all of a negative hold the entry would cancel it, and the
# raised system be singular along the row.) At least twofold, and at most
# 2^40 at a time.
(_raisedBy(ρ::RealT)::RealT) where {RealT<:Real} =
    clamp(ρ > 0 ? ρ - 1 : (1 - ρ) / 2, RealT(2), RealT(2)^40)

# The diagonal that a factorization's readings raise the point's to, or
# nothing where they raise no row: two passes of one model (`_sweptRaise`),
# one for each part of the hold (`_guardReading`).
#
# Against the cores: the rows that they amplify beyond the bound, of what
# the equalities leave of them, each raised to what the cores hold it by
# (`_raisedBy`), and a row that they hold beyond reading started again
# (`_restarted`).
#
# Against the equalities, the cores taken out: a row is brought level with
# the others and no further. One that they amplify beyond the bound is
# raised to what they hold it by, or to `level`, the largest entry of the
# diagonal as it was given, where that is less (their hold is a
# prescription and no stiffness: an entry above the others would weigh on
# the rows around it by the value that the equalities give the row); and
# one of their own rows (`theirs`) goes to `level`. Only where that is
# twofold at the least, and where the model shows the raise to bring the
# rows' amplification down: the rows that a tie holds level are amplified
# by its size, which no entry changes, and stay as they are.
#
# :dense where a pass would raise more than `most` rows (`_sweptRaise`).
function _raisedDiagonal(setup::_ColumnFactor{T, RealT},
                         small::_SmallSystem{T}, d̂::AbstractVector{RealT},
                         reading::NamedTuple; amplification::Real = 16,
                         level::Real = Inf, final::Bool = false,
                         most::Integer = setup.n
                         )::Union{Nothing, Symbol, AbstractVector
                                  } where {T, RealT}
    (; soft, ρ, read, readings, open, theirs, lost, ties, cores) = reading
    higher = d̂
    low = d̂ .< RealT(level) / 2
    if small.p > 0 && any(low .& (theirs .| (ties .> amplification)))
        k = size(small.TD, 1) - small.p
        higher = _sweptRaise(setup, small, Matrix{T}(I, k, k), d̂,
                             ifelse.(theirs .& low, RealT(level), d̂), ties,
                             read, open, theirs; amplification, level, most)
        higher === nothing && return :dense
    end
    if any(lost) || any(abs.(cores) .> amplification)
        start = _restarted.(lost, setup.leverage, d̂, ρ, maximum(d̂),
                            1 - 1 / amplification)
        against = _sweptRaise(
            setup, small, soft, d̂, start, ρ, read, readings, lost .| theirs;
            amplification, final, share = ifelse.(theirs, one(RealT), open),
            most)
        against === nothing && return :dense
        higher = max.(higher, against)
    end
    return any(higher .!= d̂) ? higher : nothing
end

# The diagonal raised until no row is amplified beyond the bound, settled
# from the factorization at d̂₀ and no Gram matrix. In the rows' own scale,
# Ĝ = D̂₀^(1/2)Â₀⁻¹D̂₀^(1/2) = I − X̃HX̃ᴴ (its diagonal the readings 1 − λᵢ),
# and with the rows S raised by the factors 1 + γᵢ since, the scaled
# inverse's diagonal is
#
#     Ĝᵢᵢ − Ĝᵢ,S(Γ⁻¹ + Ĝ_SS)⁻¹Ĝ_S,ᵢ,
#
# a product of the order of the rows by the raised rows by the columns at
# each round, where a Gram matrix has the columns squared. Ĝ's columns of
# the raised rows are taken through their rows of the point's factor,
# Ĝ_SS = (I − V_SᴴV_S) + V_S,loᴴ(I + Ŝ)⁻¹V_S,lo and X̃T_D⁻¹(PV_S) for the
# other rows (`_leftOf`), so that a row far below its hold is modelled as
# well as it is read. The rows raised and those whose term is a quarter are
# read; the others stay within the bound. In the working precision: these
# readings choose the rows and their entries, and the factorization made at
# the diagonal they give is what the solve reads.
#
# `soft`: (I + Ŝ)⁻¹, or the identity for the model with the cores taken
# out, whose readings are what the equalities leave of the rows. `start`:
# d̂₀ with the rows that have no reading (`lost`) where they start from
# (`_restarted`: at the largest entry, as an entry that is not positive
# does, or raised by the most a reading raises); the model leaves these
# rows out. `share`: what the equalities leave of each row, by which its
# reading counts against the bound and its entry is raised (nothing: by all
# of it). `final`: the last time the diagonal may be raised, when every row
# beyond the bound goes to the largest entry at the least.
#
# `level`: finite for the pass against the equalities (`_raisedDiagonal`).
# No row is raised above it, nor by less than twofold; the rows go by the
# size of their amplification, the largest and those within the bound's
# factor of it first; and a round is kept only where the model shows it to
# halve what the rows that it raises are amplified by, and to leave no row
# amplified by more than the largest was, or than the bound. The first
# round that does not is undone, and ends the pass.
#
# What it costs. Ĝ's columns of the s raised rows over the rows are an
# array of the rows by s, and a round's readings a product of the rows by
# s². They are kept while s is at most the factor's columns k, where that
# is the factor's own size and less than a Gram matrix's work. Beyond, the
# columns are not formed (`_droppedBy`): the one thing read of them is the
# diagonal of B·inner⁻¹·Bᴴ, off the raised rows qᵢNqᵢᴴ/d̂₀ᵢ with
# N = Y·inner⁻¹·Yᴴ of the columns' order and Y = T_D⁻¹(PV_S), one product
# Q_E N over the rows and a sum along each row: the factor's size and a
# Gram matrix's work a round, whatever s. `most`: the most rows that the
# pass may raise; nothing where it would raise more, before anything of
# their number is made.
function _sweptRaise(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                     soft::Matrix{T}, d̂₀::AbstractVector{RealT},
                     start::AbstractVector{RealT}, ρ₀::AbstractVector{RealT},
                     read₀::AbstractVector{Bool},
                     left₀::AbstractVector{RealT}, lost::AbstractVector{Bool};
                     amplification::Real = 16, final::Bool = false,
                     share::Union{Nothing, AbstractVector{RealT}} = nothing,
                     level::Real = Inf, most::Integer = setup.n
                     )::Union{Nothing, AbstractVector{RealT}} where {T, RealT}
    n, k, p, QE = setup.n, size(setup.QE, 2), small.p, setup.QE
    largest = maximum(d̂₀)
    capped = isfinite(level)
    d̂ = copy(start)
    ρ = ifelse.(lost, one(RealT), ρ₀)
    known, left = copy(read₀), copy(left₀)
    # (Y: the raised rows' columns in the point's factor, T_D⁻¹(PV_S); B:
    # Ĝ's columns of them over the rows, while they are at most k; `own`:
    # Ĝ's rows of them, Ĝ_SS, on the host.)
    S, V, Y = Int[], zeros(T, k, 0), zeros(T, k, 0)
    B, own = similar(QE, T, n, 0), zeros(T, 0, 0)
    for _ in 1:_GUARD_LIMITS.raises
        if capped
            target = min.(d̂ .* _raisedBy.(ρ), RealT(level))
            can = (abs.(ρ) .> amplification) .& (target .>= 2 .* d̂)
            worst = maximum(ifelse.(can, abs.(ρ), zero(RealT)))
            over = _hostIndices(can .& (abs.(ρ) .* amplification .>= worst))
            higher = _entriesAt(target, over)
        else
            counted = share === nothing ? ρ : ρ .* share
            over = _hostIndices(abs.(counted) .> amplification)
            higher = _entriesAt(d̂, over) .*
                     _raisedBy.(_entriesAt(counted, over))
            final && (higher .= max.(higher, largest))
        end
        isempty(over) && break
        before = (; entries = _entriesAt(d̂, over), ρ = copy(ρ))
        _writeEntries!(d̂, over, higher)
        new = setdiff(over, S)
        length(S) + length(new) > most && return nothing
        if !isempty(new)
            Vn = first(_leftOf(setup, small, soft, d̂₀, new))
            PV = copy(Vn)
            PV[p+1:k, :] .-= multiply(soft, Vn[p+1:k, :])
            Yn = solveTriangular(small.TD, PV; upper = true)
            S, V, Y = [S; new], hcat(V, Vn), hcat(Y, Yn)
            Vlo = V[p+1:k, :]
            own = (I - multiply(V', V)) .+
                  multiply(Vlo', multiply(soft, Vlo))
            if length(S) <= k
                columns = .-multiply(QE, _movedTo(QE, Yn)) ./ sqrt.(d̂₀)
                B = _writeRows!(hcat(B, columns), S, own)
            else
                B = similar(QE, T, n, 0)
            end
        end
        inner = Matrix(Diagonal(
            _entriesAt(d̂₀, S) ./
            (_entriesAt(d̂, S) .- _entriesAt(d̂₀, S)))) .+ own
        drop = length(S) <= k ?
               real.(vec(sum(_rightDivided(B, inner) .* conj.(B);
                             dims = 2))) :
               _droppedBy(QE, d̂₀, Y, own, inner, S)
        fresh = _hostIndices(.!known .& .!lost .&
                             (abs.(drop) .> RealT(1) / 4))
        if !isempty(fresh)
            _writeEntries!(left, fresh,
                           _leftOf(setup, small, soft, d̂₀, fresh)[2])
            _writeEntries!(known, fresh, true)
        end
        ρ .= _reading.(known, lost, d̂, d̂₀, left, drop, ρ)
        if capped && !_broughtDown(ρ, before.ρ, over, amplification)
            _writeEntries!(d̂, over, before.entries)
            break
        end
    end
    return d̂
end

# The diagonal of B·inner⁻¹·Bᴴ for Ĝ's columns B of the raised rows S,
# without B (`_sweptRaise`): off the raised rows its row i is −qᵢY/√d̂₀ᵢ, so
# that the entry is qᵢNqᵢᴴ/d̂₀ᵢ with N = Y·inner⁻¹·Yᴴ on the host, one
# product Q_E N over the rows and a sum along each row; on the raised rows
# it is that of own·inner⁻¹·ownᴴ, on the host. (Y and `own` one above the
# other: one factorization of `inner` for both.)
function _droppedBy(QE::AbstractMatrix{T}, d̂₀::AbstractVector{RealT},
                    Y::Matrix{T}, own::Matrix{T}, inner::Matrix{T},
                    S::Vector{Int})::AbstractVector{RealT} where {T, RealT}
    k = size(Y, 1)
    over = _rightDivided([Y; own], inner)
    N = multiply(over[1:k, :], Matrix(Y'))
    N = (N .+ N') ./ 2
    drop = real.(vec(sum(multiply(QE, _movedTo(QE, N)) .* conj.(QE);
                         dims = 2))) ./ d̂₀
    return _writeEntries!(drop, S, real.(vec(sum(
        over[k+1:end, :] .* conj.(own); dims = 2))))
end

# Whether a round of the pass against the equalities brought the
# amplification down: what the rows `over` that it raised are amplified by
# halved at the least, and no row amplified by more than the largest was
# before it, or than the bound.
function _broughtDown(ρ::AbstractVector{RealT}, before::AbstractVector{RealT},
                      over::Vector{Int}, amplification::Real
                      )::Bool where {RealT}
    worst(v::AbstractVector)::RealT = maximum(abs, v)
    return worst(_entriesAt(ρ, over)) <= worst(_entriesAt(before, over)) / 2 &&
           worst(ρ) <= max(worst(before), RealT(amplification))
end

# The limits of the guard. `sweeps`: the most times that rows are raised
# and the point's factor is made again, so that a point takes four Gram
# matrices at the most (two as a rule: developer notes §6, "The merged
# solve"). `raises`: the most rounds in which one sweep's model raises the
# rows still beyond the bound, each by the most a reading raises
# (`_raisedBy`: twofold at the least); what they leave the next sweep
# reads again. `raised`: the most rows that a point raises unless its caller
# says otherwise (`_factoredPoint`'s `most`), the default of the direct
# methods' `raisedRows`. The raised rows' own systems are of their order,
# factored at each round of a sweep and once more in the wide type for the
# solves (`_raisedCorrection`), so that their work grows with the cube of
# their number whatever the rows and the columns: a quarter of a second at
# this many, as the dense solve's limit is (`_DENSE_ROWS`).
const _GUARD_LIMITS = (; sweeps = 3, raises = 12, raised = 256)

# A row's entry where the sweep against the cores starts from: its own; and
# for a row that is not read (`lost`) the largest entry where its leverage
# ℓ is within `held` and it is below that, else raised by the most a
# reading raises. At the largest entry the columns hold a row by ℓ/(1 − ℓ)
# of it at the most, ℓ its leverage in the held factor (cores of one sign:
# the hold is at most q_EᵢᴴN₋ᵢ⁻¹q_Eᵢ, N₋ᵢ the Gram matrix without the row,
# which is at least (I − q_Eᵢq_Eᵢᴴ) over the largest entry), so that it is
# within the bound there where ℓ ≤ 1 − 1/τ, and the next factorization
# reads it.
(_restarted(lost::Bool, ℓ::Real, d₀::RealT, ρ₀::RealT, largest::RealT,
            held::Real)::RealT) where {RealT<:Real} =
    !lost ? d₀ : ℓ <= held && d₀ < largest ? largest : d₀ * _raisedBy(ρ₀)

# What a row is amplified by once the rows of the sweep are raised: for a
# row that is read, from its reading less what the raised rows take of it.
(_reading(known::Bool, lost::Bool, d̂::RealT, d̂₀::RealT, left::RealT,
          drop::RealT, ρ::RealT)::RealT) where {RealT<:Real} =
    known && !lost ? inv(d̂ / d̂₀ * (left - drop)) : ρ

# The small matrices of the rows raised: δ = d̂_S − d_S, the rows Q_E,S,
# G_S = Q_E,SᴴD̂_S⁻¹, M_S with D̂⁻¹(E_S + Q_E M_S) the point's solve of unit
# loads on the rows (`_pointCoordinates`, on the equalities' directions),
# K = diag(dᵢ/(d̂ᵢδᵢ)) − G_SᴴM_S with its LU factorization, and d̂_S, in the
# wide type: the small system's solutions for them to that type's rounding
# (`tight`), since K may be far worse conditioned than the rows it corrects.
function _raisedCorrection(setup::_ColumnFactor{T, RealT, TW},
                           d::AbstractVector{RealT},
                           d̂::AbstractVector{RealT}, raised::Vector{Int},
                           small::_SmallSystem{T, TW}
                           )::NamedTuple where {T, RealT, TW}
    dS, d̂S = TW.(_entriesAt(d, raised)), TW.(_entriesAt(d̂, raised))
    δ = d̂S .- dS
    QS = TW.(_gatheredRows(setup.QE, raised))                   # s × k
    G = Matrix(QS') ./ transpose(d̂S)                      # k × s
    Z = reduce(hcat, [_pointCoordinates(small, G[:, j], nothing, nothing;
                                        tight = true) for j in axes(G, 2)])
    M = solveTriangular(small.TD, Z; upper = true)
    K = Matrix(Diagonal(dS ./ (d̂S .* δ))) .- multiply(Matrix(G'), M)
    K = (K .+ K') ./ 2
    return (; δ, QS, M, K, F = factorLU(K), d̂S)
end
