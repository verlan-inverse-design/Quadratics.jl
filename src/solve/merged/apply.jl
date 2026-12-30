# The merged solve: the solve at a point and its rounds.

# x for q's own right-hand side, b with the force of the groups' offsets
# and the equalities' own, at the point; or A⁻¹w on the equalities'
# directions for a column w, or the columns of a matrix. With `rounds`, the
# rounds are taken column by column (`_refinedRounds`):
# on the errors of the form on the basis, in factored form
# (`_factoredErrors`), and then as many on those of the quadratic as stored
# (`_storedErrors`); or, `residual = :given` and no equalities, on the stored
# quadratic's multiplied out and rounded by the package (`_givenErrors`).
# Returns x and (; rounds, stored, estimate, cancellation, steps, widened):
# the rounds kept of each kind (the fewest of the columns), their estimate
# of x's error (Inf without rounds), max|rhsᵢ/d̂ᵢ| / max|xᵢ|, what the sum
# that forms x cancels, and the small system's steps and solves in the wide
# type so far.
function _pointSolve(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                     w::Union{Nothing, AbstractVecOrMat} = nothing;
                     rounds::Integer = 0, residual::Symbol = :factored,
                     complement::Bool = false
                     )::Tuple where {T, RealT, TW}
    q = _workingQuadratic(q)
    own = w === nothing
    (; pointwise, setup) = point
    given = own ? _ownSide(q) :
            _isOnDevice(setup.QE) ?
            _movedTo(setup.QE, eltype(w) === T ? w : T.(w)) : Array{T}(w)
    # (In the basis of the pointwise factorization where there is one: the
    # right-hand sides brought in by T⁻¹, the solutions out by T⁻ᴴ.)
    b = _toFactorBasis(pointwise, given)
    x = _applyPoint(point, b, own ? point.f : nothing,
                    own ? point.setup.φ : nothing)
    largest = maximum(abs, x)
    cancellation = iszero(largest) ? zero(RealT) :
                   maximum(abs, b ./ point.d̂) / largest
    kept, stored, estimate = 0, 0, Inf
    if rounds > 0 && (!_isOnDevice(setup.QE) ||
                      (pointwise === nothing && residual === :factored))
        # (On a device too: the rounds' products in the wide type are
        # passes over the rows there, `_timesWide` and `_adjointWide`.)
        x, kept, stored, estimate = _pointRounds(point, q, given, b, x, own;
                                                 rounds, residual)
    elseif rounds > 0
        # With couplings, and for the errors multiplied out by the package,
        # the rounds are the host's (the package's own refinement brings a
        # device's quadratic there too): the point's twin on the host, the
        # solution refined there and brought back.
        there = _pointTwin(point, q)
        refined, kept, stored, estimate = _pointRounds(
            there.point, there.quadratic, _onHost(given),
            _onHost(b), _onHost(x), own; rounds, residual)
        x = _movedTo(setup.QE, refined)
    end
    return _fromFactorBasis(pointwise, x),
           (; rounds = kept, stored, estimate, cancellation,
            steps = point.small.steps, widened = point.small.widened)
end

# The rounds of a solve at a point, where its arrays are: x, in the basis of
# the pointwise factorization where there is one, for the right-hand sides
# `given` (b in that basis); with the rounds kept of each kind (the fewest
# of the columns) and their estimate.
function _pointRounds(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                      given::AbstractVecOrMat{T}, b::AbstractVecOrMat{T},
                      x::AbstractVecOrMat{T}, own::Bool;
                      rounds::Integer, residual::Symbol = :factored
                      )::Tuple where {T, RealT, TW}
    (; pointwise) = point
    multiplied = residual === :given && point.setup.p == 0 &&
                 pointwise === nothing
    kept, stored, estimate = rounds, rounds, 0.0
    through(errors)::AbstractVector = _applyPoint(point, errors...)
    held = _factorEqualities(point.setup)
    # (The stored quadratic's errors at the solution on the equalities' set
    # in the wide type: `_ontoSet`.)
    function onStored(z::AbstractVector, side::AbstractVector{T}
                      )::AbstractVector
        back = _ontoSet(held, TW.(z), own)
        return T.((back .- TW.(z)) .+
                  through(_storedErrors(point, q, side, back, own)))
    end
    for j in axes(x, 2)
        rhs = b isa AbstractVector ? b : b[:, j]
        side = given isa AbstractVector ? given : given[:, j]
        y = x isa AbstractVector ? x : x[:, j]
        if multiplied
            y, k, e = _refinedRounds(
                z -> _applyPoint(point, _givenErrors(
                         q, z, own ? nothing : side), nothing, nothing),
                y, _unitRoundoff(T), rounds)
            k₂ = 0
        else
            y, k, e = _refinedRounds(
                z -> through(_factoredErrors(point, rhs, z, own)), y,
                _unitRoundoff(T), rounds)
            y, k₂, e₂ = _refinedRounds(z -> onStored(z, side), y,
                                       _unitRoundoff(T), rounds)
            k₂ > 0 && (e = e₂)
        end
        x isa AbstractVector ? (x = y) : (x[:, j] .= y)
        kept, stored = min(kept, k), min(stored, k₂)
        estimate = max(estimate, e)
    end
    return x, kept, stored, estimate
end

# A point on a device as the same point on the host, with the quadratic
# there (the package's `_movedTo`): the setup's twin, the same small
# system, and the pointwise factorization made again on the host where
# there is one.
function _pointTwin(point::_FactoredPoint{T, RealT, TW}, q::Quadratic
                    )::NamedTuple where {T, RealT, TW}
    quadratic = _movedTo(T[], q)
    twin = _FactoredPoint{T, RealT, TW}(
        _hostTwin(point.setup), _onHost(point.d), _onHost(point.d̂),
        point.raised, point.small, point.f, point.correction, point.form,
        point.pointwise === nothing ? nothing :
        _pointwiseAt(quadratic, point.pointwise.options),
        point.done)
    return (; point = twin, quadratic)
end

# A⁻¹(rhs − U′force) on the equalities' subspace (`offsets`: theirs, or
# nothing for its directions), through the point and then the raised rows'
# correction, for a vector or the columns of a matrix. With rows raised,
# their own part of the solution is taken in the wide type throughout and
# rounded once.
# rhs, x and Q_E are over the rows, where the setup's arrays are; γ, z and
# the raised rows' small vectors are on the host.
function _applyPoint(point::_FactoredPoint{T, RealT, TW},
                     rhs::AbstractVector{T},
                     force::Union{Nothing, AbstractVector{TW}},
                     offsets::Union{Nothing, AbstractVector{TW}}
                     )::AbstractVector{T} where {T, RealT, TW}
    (; setup, raised, small, correction, d̂) = point
    QE = setup.QE
    γ = TW.(_onHost(multiply(QE', rhs ./ d̂)))
    z = _pointCoordinates(small, γ, force, offsets;
                          tight = correction !== nothing)
    along = solveTriangular(small.TD, T.(z); upper = true)
    x = (rhs .+ multiply(QE, _movedTo(QE, along))) ./ d̂
    correction === nothing && return x
    # The raised rows of x⁰ in the wide type, as K's right-hand side.
    there = _indexSet(x, raised)
    lift = solveTriangular(small.TD, z; upper = true)
    x⁰ = (TW.(_onHost(rhs[there])) .+ multiply(correction.QS, lift)) ./
         correction.d̂S
    y = _luSolution(correction.F, x⁰)
    more = multiply(QE, _movedTo(QE, T.(multiply(correction.M, y))))
    more[there] = more[there] .+ _movedTo(QE, T.(y))
    x .+= more ./ d̂
    x[there] = _movedTo(QE, T.(y ./ correction.δ))
    return x
end
function _applyPoint(point::_FactoredPoint{T}, rhs::AbstractMatrix{T},
                     force::Nothing, offsets::Nothing
                     )::AbstractMatrix{T} where {T}
    X = similar(rhs)
    for j in axes(rhs, 2)
        X[:, j] = _applyPoint(point, rhs[:, j], nothing, nothing)
    end
    return X
end

# The errors of a solution x of the form on the basis, for the right-hand
# side rhs, in factored form: with a = Uᴴx the columns' arguments in the
# wide type and any ψ̄ on the columns,
#
#     rhs − Dx − U′(W a_U + f) = ρ₀ + F′ψ̄_F + U′σ,
#     ρ₀ = rhs − Dx − Uψ̄,   σ = ψ̄_U − (W a_U + f),
#
# exactly. ψ̄ = T_E⁻¹Q_Eᴴ(rhs − Dx) leaves ρ₀ small, the part of rhs − Dx
# off the columns and what x's own rounding left: it is formed in the wide
# type and rounded once, at its own size. σ stays in the wide type, for the
# small system: multiplied out over the rows, the stiff columns' part would
# round the rest of the errors away. (F′ψ̄_F is the equalities' to take.)
# Returns ρ₀, the force −σ and the equalities' errors F′ᴴx + φ′ (`own`: for
# the quadratic's own right-hand side, with f and φ′; else without).
function _factoredErrors(point::_FactoredPoint{T, RealT, TW},
                         rhs::AbstractVector{T}, x::AbstractVector{T},
                         own::Bool)::Tuple where {T, RealT, TW}
    (; setup, small, d) = point
    return _splitErrors(setup, small.W, point.f, rhs .- d .* x,
                        TW.(rhs) .- TW.(d) .* TW.(x), x, own)
end

# The split above for the errors r of the part that is not the columns'
# (rhs − Dx, or with rule parts rhs − 𝒫x), in the wide type, with `coarse`
# the same in the working precision, which ψ̄ is taken from.
function _splitErrors(setup::_ColumnFactor{T, RealT, TW}, W::Matrix{TW},
                      f::Vector{TW}, coarse::AbstractVector{T},
                      r::AbstractVector{TW}, x::AbstractVector{T}, own::Bool
                      )::Tuple where {T, RealT, TW}
    p, k = setup.p, size(setup.QE, 2)
    (; U, Ut) = _wideColumns(setup)
    ψ̄ = solveTriangular(setup.TE,
                         TW.(_onHost(multiply(setup.QE', coarse)));
                         upper = true)
    ρ₀ = r .- _timesWide(U, ψ̄)
    a = _adjointWide(U, Ut, x, TW)
    forces = multiply(W, a[p+1:k])
    own && (forces .+= f)
    errors = own ? a[1:p] .+ setup.φ : a[1:p]
    return T.(ρ₀), forces .- ψ̄[p+1:k], errors
end

# The equalities of a setup in the wide type: their unit columns F′ with
# the factorization of their Gram matrix there, and their offsets φ′;
# nothing without equalities.
function _factorEqualities(setup::_ColumnFactor{T, RealT, TW}
                           )::Union{Nothing, NamedTuple} where {T, RealT, TW}
    p = setup.p
    p == 0 && return nothing
    (; U, Ut) = _wideColumns(setup)
    F = U[:, 1:p]
    Ft = Ut === nothing ? nothing : Ut[1:p, :]
    G = Ft === nothing ?
        reduce(hcat, [_adjointWide(F, nothing, F[:, j], TW) for j in 1:p]) :
        _wideTimes(Ft, TW.(F))
    return (; F, Ft, gram = factorLU((G .+ G') ./ 2), φ = setup.φ)
end

# x, in the wide type, moved onto the set that the equalities `held` hold,
# x − F′G⁻¹(F′ᴴx + φ′), or without `offsets` onto their directions; x
# itself without equalities. A solution rounded to the working precision
# leaves that set by ε of its length. Its errors for the quadratic as
# stored then hold what the equalities' multipliers and the stiff cores
# make of that, and near a wall, where the solution is long, the
# corrections stop at it (stiff columns and two equalities with the least
# eigenvalues at 1e-8 and 1e-7: 8.5e4 to 3.3e6 ε left by rounds on the
# stored errors that kept none). So those errors are taken at the solution
# moved onto the set, and the correction is the move with the solve.
function _ontoSet(held, x::AbstractVector{TW}, offsets::Bool
                  )::AbstractVector{TW} where {TW}
    held === nothing && return x
    measured = _adjointWide(held.F, held.Ft, x, TW)
    offsets && (measured .+= held.φ)
    return x .- _timesWide(held.F, _luSolution(held.gram, measured))
end

# The errors of x for q as stored, split the same way. The form on the
# basis is the stored quadratic to the rounding of its columns'
# representation, which a quadratic near a wall multiplies: there the two
# solutions differ by more than a rounding, and the stored one is the
# reference. The errors themselves, r = rhs − Dx − Σ U_gC_g(U_gᴴx + β_g), are
# the package's, in the wide type (`_refinedErrors`, as its own refinement
# forms them); σ = T_E⁻¹Q_Eᴴr and ρ₀ = r − [F′ U′]σ, rounded once. Their
# stiff terms are multiplied out over the rows, in the wide type: under a
# diagonal spread over many decades beside stiff cores that type's own
# rounding of them covers the weak rows' errors, the round does not
# contract and is not kept (`_refinedRounds`), which is why these come
# second, after the form's own.
function _storedErrors(point::_FactoredPoint{T, RealT, TW}, q::Quadratic,
                       rhs::AbstractVector{T}, x::AbstractVector, own::Bool
                       )::Tuple where {T, RealT, TW}
    (; setup, pointwise) = point
    p, k = setup.p, size(setup.QE, 2)
    if _isOnDevice(setup.QE)
        r = _errorsOver(q, x, own ? nothing : rhs, TW)
    else
        wide(v::AbstractVector)::Matrix{TW} = reshape(TW.(v), :, 1)
        # (x, and the errors' part off the columns, are in the basis of the
        # pointwise factorization where there is one; the errors themselves
        # are of q's own rows, and brought in by T⁻¹ in the wide type.)
        r = first(_refinedErrors(
            q, nothing, wide(_fromFactorBasis(pointwise, x)),
            own ? nothing : wide(rhs)))
        r = vec(Matrix{TW}(_toFactorBasis(pointwise, r)))
    end
    (; U, Ut) = _wideColumns(setup)
    σ = solveTriangular(setup.TE,
                        TW.(_onHost(multiply(setup.QE', T.(r))));
                        upper = true)
    ρ₀ = r .- _timesWide(U, σ)
    errors = _adjointWide(_isOnDevice(U) ? U[:, 1:p] : U,
                          Ut === nothing ? nothing : Ut[1:p, :], x, TW)
    own && (errors .+= setup.φ)
    return T.(ρ₀), .-σ[p+1:k], errors
end

# The errors of x for q as stored over the rows of a device, in the wide
# type: rhs − Ax, or for rhs = nothing q's own, b − Dx − Σ U_gC_g(U_gᴴx + β_g)
# with the diagonal's offsets as −D_t(x − o_t), what the package's
# `_solveErrors!` forms on the host; for a quadratic without couplings or
# rule parts (with them the rounds are the host's, `_pointSolve`).
function _errorsOver(q::Quadratic{T}, x::AbstractVector{TW},
                     rhs::Union{Nothing, AbstractVector{T}}, ::Type{TW}
                     )::AbstractVector{TW} where {T, TW}
    own = rhs === nothing
    if own && q.offsets !== nothing
        r = fill!(similar(x), 0)
        for part in q.offsets
            r .-= part.d .* (x .- part.o)
        end
    else
        r = q.D === nothing ? fill!(similar(x), 0) : .-(q.D.diag .* x)
    end
    for g in something(q.lowRank, ())
        g.hard && continue
        rows = _supportRows(collect(1:q.n), q.layout, g.support)
        whole = rows == 1:q.n
        there = whole ? (:) : _indexSet(x, rows)
        ζ = _adjointWide(g.U, nothing, whole ? x : x[there], TW)
        own && (ζ .+= TW.(_onHost(g.β)))
        term = _timesWide(g.U, multiply(TW.(_onHost(g.C)), ζ))
        whole ? (r .-= term) : (r[there] = r[there] .- term)
    end
    own ? (q.b === nothing || (r .+= q.b)) : (r .+= rhs)
    return r
end

# The errors b − Ax of q as given at x, in the wide type, rounded once: the
# package's own (`_refinedErrors`, which the refinement of src/solve/
# refinement.jl forms them by), on the host.
function _givenErrors(q::Quadratic{T}, x::AbstractVector{T},
                      w::Union{Nothing, AbstractVector} = nothing
                      )::AbstractVector{T} where {T}
    TW = extendedType(T)
    wide(v::AbstractVector)::Matrix = reshape(TW.(_onHost(v)), :, 1)
    E, _ = _refinedErrors(q, nothing, wide(x),
                               w === nothing ? nothing : wide(w))
    return _onDeviceOf(x, T.(vec(E)))
end

# The rounds of `columnSolveWith` on x: `correction(y)` is the solve of the
# errors of the quadratic as given at y through the same elimination
# (nothing where it cannot be formed), u the working precision's unit
# roundoff. Returns x, the rounds kept and the estimate (the last correction
# formed relative to ‖x‖; Inf where none could be).
function _refinedRounds(correction::Function, x::AbstractVector, u::Float64,
                        rounds::Integer)::Tuple
    roundsTaken, remaining = 0, Inf
    relative(ν::Float64, y::AbstractVector)::Float64 =
        ν / max(Float64(norm(y)), floatmin(Float64))
    δ = correction(x)
    for round in 1:rounds
        δ === nothing && break
        ν = Float64(norm(δ))
        isfinite(ν) || break
        remaining = relative(ν, x)
        moved = x .+ δ
        if ν <= u / 2 * Float64(norm(moved))
            x, roundsTaken = moved, round
            remaining = relative(ν, x)
            break
        end
        next = correction(moved)
        (next !== nothing &&
         Float64(norm(next)) <= _SMALL_LIMITS.contraction * ν) || break
        x, roundsTaken, δ = moved, round, next
        remaining = relative(Float64(norm(next)), x)
    end
    return x, roundsTaken, remaining
end
