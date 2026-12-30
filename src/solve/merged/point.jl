# The merged solve: the point at a diagonal, its small system and its guard.

# The point of a setup at the diagonal d and the core and force W, f on the
# setup's columns (`_factorCore`); or :unsupported (no positive entry in the
# diagonal), or :dense (more than `most` rows would be raised: half of
# them unless the caller says otherwise).
# `amplification`: the bound τ; `sweeps`: the most times rows are raised and
# the factor made again; `from`: the point before it on the same setup,
# whose raised rows start raised here where they still are far above their
# entries. The diagonal and what is made of it stay over the rows, where the
# setup's arrays are: each step of the guard is a pass or a sum there, and
# only the rows that it reads or raises come to the host.
function _factoredPoint(setup::_ColumnFactor{T, RealT, TW},
                        d::AbstractVector{RealT}, W::Matrix{TW}, f::Vector{TW};
                        amplification::Real = 16, sweeps::Integer = 3,
                        from = nothing, diagnose::Bool = false, form = nothing,
                        pointwise = nothing, most::Integer = length(d) ÷ 2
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
    grams, swept, κN, rung = 0, 0, RealT(NaN), :held
    small, ρ = nothing, RealT[]
    while true
        TD, κN, rung = _pointGram(setup, d̂; diagnose)
        grams += 1
        small = _smallSystem(TD, setup, W)
        H, soft = _heldAgainst(small)
        ρ, read, left = _amplified(setup, small, soft, d̂, H)
        lost = _unread(setup, read, left)
        ((!any(lost) && all(<=(amplification), abs.(ρ))) || swept == sweeps) &&
            break
        d̂ = _sweptRaise(setup, small, soft, d̂, ρ, read, left, lost;
                         amplification, final = swept == sweeps - 1)
        count(d̂ .!= d) > most && return :dense
        swept += 1
    end
    raised = _hostIndices(d̂ .!= d)
    length(raised) > most && return :dense
    correction = isempty(raised) ? nothing :
                 _raisedCorrection(setup, d, d̂, raised, small)
    done = (; grams, sweeps = swept, raised = length(raised),
            left = isempty(ρ) ? one(RealT) : maximum(abs, ρ), κN,
            κK = correction === nothing || !diagnose ? one(RealT) :
                 _conditionNumber(RealT.(real.(correction.K))),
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
# T_D (N = T_DᴴT_D), with N's condition number where asked. Where N is not
# positive definite in the working precision the factor is made at the
# point, of D̂^(-1/2)Q_E, by the column factor's rungs (`_factorOf`).
function _pointGram(setup::_ColumnFactor{T, RealT}, d̂::AbstractVector{RealT};
                    diagnose::Bool = false)::Tuple where {T, RealT}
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
    κN = RealT(NaN)
    if diagnose && !isempty(N)
        values = hermitianEigenvalues(N)
        κN = values[1] > 0 ? values[end] / values[1] : RealT(Inf)
    end
    TD, definite = _upperCholesky(N)
    definite && return TD, κN, :held
    _, TD, rung = _factorOf(QE ./ roots)
    size(TD, 1) == size(TD, 2) ||
        error("the factor at the point has fewer rows than columns")
    return TD, κN, rung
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
                               0, 0)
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

# F⁻¹B for the factorization of fl(I + Ŝ) in the working precision.
function _smallFactorSolve(small::_SmallSystem{T}, B::AbstractVecOrMat{T}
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

# The condition number of a small matrix by its singular values (for the
# record: `diagnose`).
function _conditionNumber(A::Matrix{RealT})::RealT where {RealT<:Real}
    isempty(A) && return one(RealT)
    σ = singularValues(A)
    return σ[end] > 0 ? σ[1] / σ[end] : RealT(Inf)
end

# T̂y = T_D(T_E y) and T̂ᴴy for y in the wide type: the two factors one
# after the other, so that their product is not rounded.
(_ontoFactors(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
              )::Vector{TW}) where {T, TW} =
    vec(_wideTimes(small.TD, _wideTimes(small.TE, y)))
(_backFactors(small::_SmallSystem{T, TW}, y::AbstractVector{TW}
              )::Vector{TW}) where {T, TW} =
    vec(_wideTimes(small.TEt, _wideTimes(small.TDt, y)))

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
# refinement does not reach.
function _solveSmall!(small::_SmallSystem{T, TW}, v::AbstractVector{TW};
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
    g = vec(_wideTimes(small.TEt, γ))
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
# small the row's entry is beside what holds it. Returns V (k × the rows)
# and the readings.
function _leftOf(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                 soft::Matrix{T}, d̂::AbstractVector{RealT}, rows::Vector{Int}
                 )::Tuple where {T, RealT}
    X = Matrix(_gatheredRows(setup.QE, rows)') ./
        transpose(sqrt.(_entriesAt(d̂, rows)))
    V = solveTriangular(small.TD, X; upper = true, adjoint = true)
    lo = small.p+1:size(V, 1)
    Vlo = V[lo, :]
    left = (1 .- vec(sum(abs2, V; dims = 1))) .+
           real.(vec(sum(conj.(Vlo) .* multiply(soft, Vlo); dims = 1)))
    return V, left
end

# What dividing each row by its d̂ᵢ amplifies, with its sign:
# ρᵢ = 1/(d̂ᵢ(Â⁻¹)ᵢᵢ) = 1/(1 − λᵢ), λᵢ = x̃ᵢᴴHx̃ᵢ, in the working precision:
# (Â⁻¹)ᵢᵢ = 1/(d̂ᵢ + sᵢ) with sᵢ what the columns hold the row by beside its
# entry, so that ρᵢ = 1 + sᵢ/d̂ᵢ, negative where cores of negative sign hold
# it by more than the entry. A row with ‖q_Eᵢ‖²‖H‖/d̂ᵢ ≤ 1/2 is amplified by
# two at the most and has that bound for its reading: its leverage in the
# held factor against the point's small matrix, one comparison a row (‖H‖
# by its largest column sum). The others are few, and are read (`_leftOf`).
# Returns ρ, which rows were read, and their readings 1 − λᵢ (one for the
# others).
function _amplified(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                    soft::Matrix{T}, d̂::AbstractVector{RealT}, H::Matrix{T}
                    )::Tuple where {T, RealT}
    share = setup.leverage .* opnorm(H, 1) ./ d̂
    ρ = 1 ./ (1 .- min.(share, RealT(1) / 2))
    read = share .> RealT(1) / 2
    left = fill!(similar(d̂), 1)
    rows = _hostIndices(read)
    if !isempty(rows)
        readings = last(_leftOf(setup, small, soft, d̂, rows))
        _writeEntries!(left, rows, readings)
        _writeEntries!(ρ, rows, inv.(readings))
    end
    return ρ, read, left
end

# The rows whose reading does not tell the entry from zero: 1 − λᵢ within
# 8k roundings of zero, which is what the reading's difference from one is
# right to (three bits of it at the least otherwise), the row held by more
# than about 1/(8kε) times its entry. What such a row is amplified by is
# not read, only that it is beyond every bound.
(_unread(setup::_ColumnFactor{T, RealT}, read::AbstractVector{Bool},
         left::AbstractVector{RealT})::AbstractVector{Bool}) where {T, RealT} =
    read .& (abs.(left) .<= 8 * size(setup.QE, 2) * eps(RealT))

# By how much the entry of a row amplified by ρ is raised: to what the
# columns hold the row by, sᵢ = d̂ᵢ(ρ − 1), where that is positive, at which
# the row is amplified by two; to half of it where it is negative, at which
# the entry and the hold leave half the hold between them, amplified by one.
# (Raised to all of a negative hold the entry would cancel it, and the
# raised system be singular along the row.) At least twofold, and at most
# 2^40 at a time.
(_raisedBy(ρ::RealT)::RealT) where {RealT<:Real} =
    clamp(ρ > 0 ? ρ - 1 : (1 - ρ) / 2, RealT(2), RealT(2)^40)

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
# A row that is not read (`lost`: `_unread`) starts again at the largest
# entry, as an entry that is not positive does: at the largest entry the
# columns hold a row by ℓ/(1 − ℓ) of it at the most, ℓ its leverage in the
# held factor (cores of one sign: the hold is at most q_EᵢᴴN₋ᵢ⁻¹q_Eᵢ, N₋ᵢ
# the Gram matrix without the row, which is at least (I − q_Eᵢq_Eᵢᴴ) over
# the largest entry), so that it is within the bound there where
# ℓ ≤ 1 − 1/τ, and the next factorization reads it. A row of more leverage
# than that, or at the largest entry already, is raised by the most a
# reading raises (`_raisedBy`). The model leaves these rows out. `final`: the
# last time the diagonal may be raised, when every row beyond the bound
# goes to the largest entry at the least.
function _sweptRaise(setup::_ColumnFactor{T, RealT}, small::_SmallSystem{T},
                     soft::Matrix{T}, d̂₀::AbstractVector{RealT},
                     ρ₀::AbstractVector{RealT}, read₀::AbstractVector{Bool},
                     left₀::AbstractVector{RealT}, lost::AbstractVector{Bool};
                     amplification::Real = 16, rounds::Integer = 12,
                     final::Bool = false
                     )::AbstractVector{RealT} where {T, RealT}
    n, k, p, QE = setup.n, size(setup.QE, 2), small.p, setup.QE
    largest = maximum(d̂₀)
    d̂ = _restarted.(lost, setup.leverage, d̂₀, ρ₀, largest,
                   1 - 1 / amplification)
    ρ = ifelse.(lost, one(RealT), ρ₀)
    known, left = copy(read₀), copy(left₀)
    # (B: Ĝ's columns of the raised rows, over the rows; `own`: its rows of
    # them, Ĝ_SS, on the host.)
    S, V = Int[], zeros(T, k, 0)
    B, own = similar(QE, T, n, 0), zeros(T, 0, 0)
    for _ in 1:rounds
        over = _hostIndices(abs.(ρ) .> amplification)
        isempty(over) && break
        higher = _entriesAt(d̂, over) .* _raisedBy.(_entriesAt(ρ, over))
        final && (higher .= max.(higher, largest))
        _writeEntries!(d̂, over, higher)
        new = setdiff(over, S)
        if !isempty(new)
            Vn = first(_leftOf(setup, small, soft, d̂₀, new))
            PV = copy(Vn)
            PV[p+1:k, :] .-= multiply(soft, Vn[p+1:k, :])
            columns = .-multiply(
                QE, _movedTo(QE, solveTriangular(small.TD, PV;
                                                 upper = true))) ./
                      sqrt.(d̂₀)
            B, S, V = hcat(B, columns), [S; new], hcat(V, Vn)
            Vlo = V[p+1:k, :]
            own = (I - multiply(V', V)) .+
                  multiply(Vlo', multiply(soft, Vlo))
            _writeRows!(B, S, own)
        end
        inner = Matrix(Diagonal(
            _entriesAt(d̂₀, S) ./
            (_entriesAt(d̂, S) .- _entriesAt(d̂₀, S)))) .+ own
        drop = real.(vec(sum(_rightDivided(B, inner) .* conj.(B); dims = 2)))
        fresh = _hostIndices(.!known .& .!lost .&
                             (abs.(drop) .> RealT(1) / 4))
        if !isempty(fresh)
            _writeEntries!(left, fresh,
                           last(_leftOf(setup, small, soft, d̂₀, fresh)))
            _writeEntries!(known, fresh, true)
        end
        ρ .= _reading.(known, lost, d̂, d̂₀, left, drop, ρ)
    end
    return d̂
end

# A row's entry where the sweep starts from: its own; and for a row that is
# not read (`lost`) the largest entry where its leverage ℓ is within `held`
# and it is below that, else raised by the most a reading raises.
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
