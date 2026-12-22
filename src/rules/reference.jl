# The reference rules (developer notes §11): DenseRule, an OperatorRule with a
# dense R₀, and DensePortRule, a PortRule with dense ports. They provide the
# optional methods that the routes read, exactly (norms, dense
# eigendecompositions and Bunch–Kaufman counts on the host, preconditioners;
# no witnesses), and can withhold their factorization, so that each route of
# the coupled methods can be tested against them, and a new rule against
# them in the conformance kit (src/rules/conformance.jl). The types are in
# src/types.jl.

# =============================================================================
# DenseRule: R(ϑ) = w·R₀ + Diagonal(d)
# =============================================================================

function DenseRule(R₀::AbstractMatrix; factorization::Bool = true,
                   preconditioner::Symbol = :spectral)::DenseRule
    size(R₀, 1) == size(R₀, 2) || throw(DimensionMismatch(
        "R₀ must be square; got $(size(R₀))"))
    _checkRulePreconditioner(preconditioner)
    R = _copyAs(float(eltype(R₀)), R₀)        # materializes Hermitian(…)
    all(R .== adjoint(R)) || throw(ArgumentError(
        "R₀ must be Hermitian (symmetric when real); wrap it in " *
        "`Hermitian(R₀)` to symmetrize"))
    RealT = real(eltype(R))
    values = size(R, 1) == 0 ? RealT[] : hermitianEigen(_onHost(R))[1]
    return DenseRule{typeof(R), RealT}(R, maximum(abs, values;
                                                  init = zero(RealT)),
                                       factorization, preconditioner)
end

function applyOperator!(Y::AbstractVecOrMat, rule::DenseRule,
                        X::AbstractVecOrMat)::AbstractVecOrMat
    return multiply!(Y, rule.R₀, X)
end

operatorNormBound(rule::DenseRule)::Real = rule.normR₀

function operatorDiagonal(rule::DenseRule)::AbstractVector
    m = size(rule.R₀, 1)
    return real.(view(rule.R₀, 1:(m + 1):m^2))
end

hasRuleFactorization(rule::DenseRule)::Bool = rule.factorization

ruleFactorization(rule::DenseRule, ϑ::DiagonalParameter,
                  σ::Real)::_DenseFactorization =
    _denseFactorization(_denseRuleMatrix(rule, ϑ, σ), ϑ.d)

function rulePreconditioner(rule::DenseRule, ϑ::DiagonalParameter,
                            σ::Real)::Any
    rule.preconditioner === :identity && return _IdentityPreconditioner()
    rule.preconditioner === :diagonal &&
        return _jacobiPreconditioner(ϑ.weight .* operatorDiagonal(rule) .+
                                     ϑ.d .- σ)
    return _spectralPreconditioner(_denseRuleMatrix(rule, ϑ, σ), ϑ.d)
end

# At an improper parameter (a complex rule on a mixed quadratic, real
# coordinates eliminated into it): the dense realified matrix, factored and
# preconditioned as the proper one is, applied through the realified rows.
hasImproperFactorization(rule::DenseRule)::Bool = rule.factorization
hasImproperPreconditioner(::DenseRule)::Bool = true

ruleFactorization(rule::DenseRule, ϑ::ImproperParameter,
                  σ::Real)::_WidelyLinear =
    _WidelyLinear(_denseFactorization(_realifiedRuleMatrix(rule, ϑ, σ),
                                      _parameterArray(ϑ.proper)))

rulePreconditioner(rule::DenseRule, ϑ::ImproperParameter, σ::Real)::Any =
    _improperPreconditioner(rule.preconditioner,
                            _realifiedRuleMatrix(rule, ϑ, σ),
                            _parameterArray(ϑ.proper))

_ruleEltype(rule::DenseRule)::Type = eltype(rule.R₀)

Adapt.adapt_structure(to, rule::DenseRule)::DenseRule =
    (R = adapt(to, rule.R₀);
     DenseRule{typeof(R), typeof(rule.normR₀)}(R, rule.normR₀,
                                               rule.factorization,
                                               rule.preconditioner))

# Two DenseRules are the same rule when their matrices and options are
# equal, so that copies made by adapting terms one by one still combine in a
# sum (`_sameRule`).
Base.:(==)(a::DenseRule, b::DenseRule)::Bool =
    a.factorization == b.factorization &&
    a.preconditioner === b.preconditioner && _sameEntries(a.R₀, b.R₀)
Base.hash(rule::DenseRule, h::UInt)::UInt =
    hash(size(rule.R₀), hash(:DenseRule, h))

Base.show(io::IO, rule::DenseRule)::Nothing =
    print(io, "DenseRule(m = ", size(rule.R₀, 1), ", factorization = ",
          rule.factorization, ", preconditioner = :", rule.preconditioner,
          ")")

# =============================================================================
# DensePortRule: R(ϑ) = Σⱼₗ Lⱼᴴ Diagonal(ϑⱼₗ) Lₗ
# =============================================================================

function DensePortRule(ports::AbstractMatrix...; factorization::Bool = true,
                       preconditioner::Symbol = :spectral)::DensePortRule
    isempty(ports) && throw(ArgumentError(
        "a DensePortRule needs at least one port matrix (L₂, …)"))
    _checkRulePreconditioner(preconditioner)
    m = size(first(ports), 1)
    all(L -> size(L) == (m, m), ports) || throw(DimensionMismatch(
        "the ports must be square and of one size; got " *
        "$(map(size, ports))"))
    T = float(mapreduce(eltype, promote_type, ports))
    like = _meetingArray("DensePortRule", ports...)
    copies = [_copyAs(T, L, like) for L in ports]
    RealT = real(T)
    norms = map(copies) do L
        host = _onHost(L)
        gram = host' * host
        values = m == 0 ? RealT[] : hermitianEigen((gram + gram') / 2)[1]
        sqrt(max(maximum(values; init = zero(RealT)), zero(RealT)))
    end
    return DensePortRule{eltype(copies), RealT}(copies, norms, factorization,
                                                preconditioner)
end

portCount(rule::DensePortRule)::Int = 1 + length(rule.ports)

function applyPort!(Y::AbstractVecOrMat, rule::DensePortRule, j::Integer,
                    X::AbstractVecOrMat)::AbstractVecOrMat
    return multiply!(Y, rule.ports[j - 1], X)
end

function applyPortAdjoint!(Y::AbstractVecOrMat, rule::DensePortRule,
                           j::Integer, X::AbstractVecOrMat)::AbstractVecOrMat
    return multiply!(Y, rule.ports[j - 1]', X)
end

portNormBound(rule::DensePortRule, j::Integer)::Real = rule.norms[j - 1]

hasRuleFactorization(rule::DensePortRule)::Bool = rule.factorization

ruleFactorization(rule::DensePortRule, ϑ::PortParameter,
                  σ::Real)::_DenseFactorization =
    _denseFactorization(_denseRuleMatrix(rule, ϑ, σ), ϑ.blocks)

function rulePreconditioner(rule::DensePortRule, ϑ::PortParameter,
                            σ::Real)::Any
    rule.preconditioner === :identity && return _IdentityPreconditioner()
    M = _denseRuleMatrix(rule, ϑ, σ)
    if rule.preconditioner === :diagonal
        m = size(M, 1)
        return _jacobiPreconditioner(_movedTo(
            view(ϑ.blocks, :, 1, 1), real.(M[1:(m + 1):m^2])))
    end
    return _spectralPreconditioner(M, ϑ.blocks)
end

hasImproperFactorization(rule::DensePortRule)::Bool = rule.factorization
hasImproperPreconditioner(::DensePortRule)::Bool = true

ruleFactorization(rule::DensePortRule, ϑ::ImproperParameter,
                  σ::Real)::_WidelyLinear =
    _WidelyLinear(_denseFactorization(_realifiedRuleMatrix(rule, ϑ, σ),
                                      _parameterArray(ϑ.proper)))

rulePreconditioner(rule::DensePortRule, ϑ::ImproperParameter,
                   σ::Real)::Any =
    _improperPreconditioner(rule.preconditioner,
                            _realifiedRuleMatrix(rule, ϑ, σ),
                            _parameterArray(ϑ.proper))

_ruleEltype(rule::DensePortRule)::Type = eltype(first(rule.ports))

Adapt.adapt_structure(to, rule::DensePortRule)::DensePortRule =
    (ports = [adapt(to, L) for L in rule.ports];
     DensePortRule{eltype(ports), eltype(rule.norms)}(
         ports, rule.norms, rule.factorization, rule.preconditioner))

Base.:(==)(a::DensePortRule, b::DensePortRule)::Bool =
    a.factorization == b.factorization &&
    a.preconditioner === b.preconditioner &&
    length(a.ports) == length(b.ports) &&
    all(_sameEntries(A, B) for (A, B) in zip(a.ports, b.ports))
Base.hash(rule::DensePortRule, h::UInt)::UInt =
    hash((length(rule.ports), size(first(rule.ports))),
         hash(:DensePortRule, h))

Base.show(io::IO, rule::DensePortRule)::Nothing =
    print(io, "DensePortRule(m = ", size(first(rule.ports), 1), ", ports = ",
          portCount(rule), ", factorization = ", rule.factorization,
          ", preconditioner = :", rule.preconditioner, ")")

# =============================================================================
# What the reference rules return
# =============================================================================

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, F::_DenseFactorization,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    any(iszero, F.values) && throw(SingularException(0))
    return _hostSolve!(Y, F.vectors, inv.(F.values), X)
end

ruleInertia(F::_DenseFactorization)::NTuple{3, Int} = F.inertia
perturbedPivots(::_DenseFactorization)::Int = 0
backwardError(F::_DenseFactorization)::Real = F.backwardError

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, M::_SpectralPreconditioner,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    return _hostSolve!(Y, M.vectors, M.inverseValues, X)
end

# The realified factorization or preconditioner on complex vectors: their
# realified rows solved, the complex rows of the result read back.
function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, F::_WidelyLinear,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    R = _realifiedRows(X)
    copyto!(Y, _complexRows(ldiv!(similar(R), F.inner, R)))
    return Y
end

ruleInertia(F::_WidelyLinear)::NTuple{3, Int} = ruleInertia(F.inner)
perturbedPivots(F::_WidelyLinear)::Int = perturbedPivots(F.inner)
backwardError(F::_WidelyLinear)::Union{Nothing, Real} = backwardError(F.inner)

function LinearAlgebra.ldiv!(Y::AbstractVecOrMat, M::_WidelyLinearDiagonal,
                             X::AbstractVecOrMat)::AbstractVecOrMat
    Y .= complex.(M.inverseRe .* real.(X), M.inverseIm .* imag.(X))
    return Y
end

# =============================================================================
# Helpers
# =============================================================================

_checkRulePreconditioner(kind::Symbol)::Bool =
    kind in (:spectral, :diagonal, :identity) || throw(ArgumentError(
        "preconditioner must be :spectral, :diagonal or :identity; got " *
        ":$kind"))

# The dense R(ϑ) − σ of a reference rule, on the host, made exactly Hermitian
# (the eigendecompositions read one triangle).
function _denseRuleMatrix(rule::DenseRule, ϑ::DiagonalParameter,
                          σ::Real)::Matrix
    M = ϑ.weight .* _onHost(rule.R₀)
    d = _onHost(ϑ.d)
    for i in axes(M, 1)               # each in M's precision
        M[i, i] += d[i]
        M[i, i] -= σ
    end
    return M
end

function _denseRuleMatrix(rule::DensePortRule, ϑ::PortParameter,
                          σ::Real)::Matrix
    blocks = _onHost(ϑ.blocks)
    m, r = size(blocks, 1), size(blocks, 2)
    T = promote_type(eltype(blocks), eltype(first(rule.ports)))
    Φ = [j == 1 ? Matrix{T}(I, m, m) : T.(_onHost(rule.ports[j - 1]))
         for j in 1:r]
    M = zeros(T, m, m)
    for j in 1:r, l in 1:r
        M .+= Φ[j]' * (blocks[:, j, l] .* Φ[l])
    end
    M = (M + M') / 2
    for i in 1:m
        M[i, i] -= σ
    end
    return M
end

# The dense realified R(ϑ) − σ of a reference rule at an improper parameter,
# on the host, on the interleaved rows (real and imaginary parts of each
# coordinate side by side): with A = R(ϑ.proper) and B the conjugate-linear
# part, x ↦ B conj(x), B = Σⱼₗ Lⱼᴴ Diagonal(conj(Kⱼₗ)) conj(Lₗ), the 2 × 2
# block of entry (i, k) is [Re A + Re B  −Im A + Im B; Im A + Im B
# Re A − Re B], made exactly symmetric.
function _realifiedRuleMatrix(rule::Union{DenseRule, DensePortRule},
                              ϑ::ImproperParameter, σ::Real)::Matrix
    A = _denseRuleMatrix(rule, ϑ.proper, zero(σ))
    B = _denseImproperMatrix(rule, _onHost(ϑ.K), size(A, 1))
    m = size(A, 1)
    RealT = real(promote_type(eltype(A), eltype(B)))
    M = zeros(RealT, 2m, 2m)
    M[1:2:end, 1:2:end] .= real.(A) .+ real.(B)
    M[1:2:end, 2:2:end] .= .-imag.(A) .+ imag.(B)
    M[2:2:end, 1:2:end] .= imag.(A) .+ imag.(B)
    M[2:2:end, 2:2:end] .= real.(A) .- real.(B)
    M = (M + M') / 2
    for i in 1:2m
        M[i, i] -= σ
    end
    return M
end

# The conjugate-linear part B of an improper part K (m × r × r, empty for
# none) on the host: Σⱼₗ Φⱼᴴ Diagonal(conj(Kⱼₗ)) conj(Φₗ), Φ₁ = I.
function _denseImproperMatrix(rule::DenseRule, K::Array,
                              m::Integer)::Matrix
    isempty(K) && return zeros(complex(real(eltype(rule.R₀))), m, m)
    return Matrix(Diagonal(conj.(K[:, 1, 1])))
end

function _denseImproperMatrix(rule::DensePortRule, K::Array,
                              m::Integer)::Matrix
    T = complex(promote_type(eltype(K), eltype(first(rule.ports))))
    B = zeros(T, m, m)
    isempty(K) && return B
    Φ = [j == 1 ? Matrix{T}(I, m, m) : T.(_onHost(rule.ports[j - 1]))
         for j in 1:size(K, 2)]
    for j in axes(K, 2), l in axes(K, 3)
        B .+= Φ[j]' * (conj.(K[:, j, l]) .* conj.(Φ[l]))
    end
    return B
end

# A reference rule's preconditioner from the dense realified matrix M:
# `:spectral`, |M|⁻¹ floored as for a proper parameter; `:diagonal`, Jacobi's
# on M's diagonal, the real and imaginary parts scaled apart (floored at √ε
# of the largest entry); `:identity`.
function _improperPreconditioner(kind::Symbol, M::Matrix, like)::Any
    kind === :identity && return _IdentityPreconditioner()
    kind === :spectral && return _WidelyLinear(_spectralPreconditioner(M, like))
    RealT = real(eltype(M))
    magnitudes = abs.(M[1:(size(M, 1) + 1):end])
    scale = maximum(magnitudes; init = zero(RealT))
    floor = sqrt(eps(RealT)) * (scale > 0 ? scale : one(RealT))
    inverse = inv.(max.(magnitudes, floor))
    return _WidelyLinearDiagonal(_movedTo(like, inverse[1:2:end]),
                                 _movedTo(like, inverse[2:2:end]))
end

# The factorization of a dense Hermitian matrix on the host: the
# eigendecomposition for solves, the inertia from Bunch–Kaufman (whose pivots
# resolve small eigenvalues relative to themselves, as the package's counts
# do), and the backward error of the eigendecomposition. `like` is an array
# on the rule's device.
function _denseFactorization(M::Matrix, like)::_DenseFactorization
    RealT = real(eltype(M))
    values, vectors = size(M, 1) == 0 ? (RealT[], zeros(eltype(M), 0, 0)) :
                                        hermitianEigen(M)
    values = RealT.(values)
    inertia = size(M, 1) == 0 ? (0, 0, 0) : hermitianInertia(M)
    reconstructed = vectors * (values .* vectors')
    scale = norm(M)
    backward = scale > 0 ? Float64(norm(M - reconstructed) / scale) : 0.0
    return _DenseFactorization(Matrix(vectors), values, inertia, backward,
                               like)
end

# |M|⁻¹ from the eigendecomposition of a dense Hermitian M, its eigenvalues
# floored at √ε of the largest: positive definite and bounded.
function _spectralPreconditioner(M::Matrix, like)::_SpectralPreconditioner
    RealT = real(eltype(M))
    values, vectors = size(M, 1) == 0 ? (RealT[], zeros(eltype(M), 0, 0)) :
                                        hermitianEigen(M)
    magnitudes = abs.(RealT.(values))
    largest = maximum(magnitudes; init = zero(RealT))
    floor = sqrt(eps(RealT)) * (largest > 0 ? largest : one(RealT))
    return _SpectralPreconditioner(Matrix(vectors),
                                   inv.(max.(magnitudes, floor)), like)
end

# Y = V (w ∘ VᴴX) on the host, X and Y on any device.
function _hostSolve!(Y::AbstractVecOrMat, V::Matrix, w::Vector,
                     X::AbstractVecOrMat)::AbstractVecOrMat
    Xh = _asMatrix(_onHost(X))
    Yh = multiply(V, w .* multiply(V', Xh))
    copyto!(Y, _movedTo(Y, Y isa AbstractVector ? vec(Yh) : Yh))
    return Y
end

# Whether two arrays hold the same entries, compared on one device (on the
# host when they live on different ones).
function _sameEntries(A::AbstractArray, B::AbstractArray)::Bool
    size(A) == size(B) || return false
    return _sameDevice(A, B) ? A == B : Array(A) == Array(B)
end
