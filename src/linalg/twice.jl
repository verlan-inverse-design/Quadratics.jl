# Twice Float64's precision as a number of the package's own, `Twice64`
# (src/types/linalg.jl; developer notes §8, "The extended type's
# arithmetic"): the supplier's two-word arithmetic, MultiFloats.jl's
# `Float64x2`, on finite numbers, with IEEE arithmetic's results where an
# infinity, a zero or a NaN enters or leaves an operation, and the
# conversions and functions that the package, LinearAlgebra and the tests
# ask of a real type. No other file names the supplier.

# =============================================================================
# The words, construction and conversion
# =============================================================================

# The two Float64s of a number, the larger first, the second at most half a
# unit in the first's last place.
@inline _words(x::Twice64)::NTuple{2, Float64} = x.value._limbs
@inline _firstWord(x::Twice64)::Float64 = x.value._limbs[1]

# Whether a result of the supplier's stands: its first word is finite and
# not zero. Otherwise an infinity, a zero or a NaN is involved, where the
# supplier's operations return NaN for most of what IEEE arithmetic defines
# (∞ + 1, 2·∞, 1/∞, 1/0, an overflow) and lose a zero's sign, and the
# result is IEEE's on the first words, with a second word of zero
# (`_onFirst`, `_ieee`). The test is one comparison of integers: a
# Float64's bits without their sign, doubled, are at least 2 and under
# those of an infinity where it is finite and not zero (0 < |x| < ∞ as
# two comparisons of floats costs an elimination half as much again;
# developer notes §8).
@inline _stands(first::Float64)::Bool =
    (reinterpret(UInt64, first) << 1) - 0x0000000000000002 <
    0xffdffffffffffffe
@inline _stands(r::Float64x2)::Bool = _stands(r._limbs[1])
@inline _onFirst(first::Float64)::Twice64 = Twice64(Float64x2((first, 0.0)))
# IEEE's result of the operation f on the first words: out of line, since
# no operation on numbers that stand takes it. It is compiled for the
# operation and for the number of its arguments (N): an elimination takes it
# at every zero that it divides, and a call that is not was 230 ns and 224
# bytes there, beside 2.5 ns for a division whose result stands (developer
# notes §8).
@noinline (_ieee(f::F, x::Vararg{Twice64, N})::Twice64) where {F, N} =
    _onFirst(f(map(_firstWord, x)...))

# A real number: the supplier's conversion, which rounds once, and the
# number as a Float64 where that is zero or not finite.
@inline function _twice(x::Real)::Twice64
    r = Float64x2(x)
    return _stands(r) ? Twice64(r) : _onFirst(Float64(x))
end
Twice64(x::Twice64) = x
Twice64(x::Real) = _twice(x)
Twice64(x::AbstractIrrational) = _twice(x)
(Twice64(x::Rational{S})) where {S} = _twice(x)

Base.Float64(x::Twice64)::Float64 = _firstWord(x)
Base.Float32(x::Twice64)::Float32 = Float32(BigFloat(x))
Base.Float16(x::Twice64)::Float16 = Float16(BigFloat(x))
# (A zero keeps its sign, and a number that is not finite is its first
# word.)
Base.BigFloat(x::Twice64;
              precision::Integer = precision(BigFloat))::BigFloat =
    isfinite(x) && !iszero(x) ? BigFloat(x.value; precision) :
                                BigFloat(_firstWord(x); precision)
Base.BigFloat(x::Twice64, ::RoundingMode;
              precision::Integer = precision(BigFloat))::BigFloat =
    BigFloat(x; precision)
Base.BigFloat(x::Twice64, ::Base.MPFR.MPFRRoundingMode;
              precision::Integer = precision(BigFloat))::BigFloat =
    BigFloat(x; precision)
# To an integer where it is one, exactly, as a Float64 converts (the
# supplier has no such conversion, which a count of steps and
# LinearAlgebra's scalings ask).
const _WHOLE_TYPES = Union{Int8, Int16, Int32, Int64, Int128, UInt8, UInt16,
                           UInt32, UInt64, UInt128, BigInt}
function (::Type{T})(x::Twice64)::T where {T <: _WHOLE_TYPES}
    isinteger(x) || throw(InexactError(nameof(T), T, x))
    return T(BigInt(_words(x)[1]) + BigInt(_words(x)[2]))
end
Base.Integer(x::Twice64)::Int = Int(x)
# To a whole type towards zero. Julia 1.10's `floor`, `ceil` and `round` to
# such a type truncate the number that they rounded by a method of each
# IEEE type (1.11 and later convert it), so the type has its own: the
# conversion of the number rounded towards zero, which is exact.
Base.trunc(::Type{T}, x::Twice64) where {T <: _WHOLE_TYPES} =
    T(round(x, RoundToZero))::T
# To `Integer` itself, an `Int` as for a Float64 (Julia 1.10's Givens
# rotations take their scaling's exponent this way).
Base.trunc(::Type{Integer}, x::Twice64)::Int = trunc(Int, x)
Base.floor(::Type{Integer}, x::Twice64)::Int = floor(Int, x)
Base.ceil(::Type{Integer}, x::Twice64)::Int = ceil(Int, x)
Base.round(::Type{Integer}, x::Twice64)::Int = round(Int, x)

Base.promote_rule(::Type{Twice64},
                  ::Type{<:Union{Bool, Integer, Rational, AbstractIrrational,
                                 Float16, Float32, Float64}}) = Twice64
Base.promote_rule(::Type{Twice64}, ::Type{BigFloat}) = BigFloat
Base.widen(::Type{Twice64}) = BigFloat

# =============================================================================
# Arithmetic
# =============================================================================

# Each operation is the supplier's where its result stands (`_stands`,
# above), and IEEE's on the first words otherwise. The sum and the product
# select between the two and do not branch, so that a loop over them is
# vectorized where the supplier's own is; the others branch, to a result
# that is made out of line.
@inline function Base.:+(x::Twice64, y::Twice64)::Twice64
    first, second = (x.value + y.value)._limbs
    stands = _stands(first)
    return Twice64(Float64x2((
        ifelse(stands, first, _firstWord(x) + _firstWord(y)),
        ifelse(stands, second, 0.0))))
end
@inline Base.:-(x::Twice64)::Twice64 = Twice64(-x.value)
@inline Base.:-(x::Twice64, y::Twice64)::Twice64 = x + (-y)
@inline function Base.:*(x::Twice64, y::Twice64)::Twice64
    first, second = (x.value * y.value)._limbs
    stands = _stands(first)
    return Twice64(Float64x2((
        ifelse(stands, first, _firstWord(x) * _firstWord(y)),
        ifelse(stands, second, 0.0))))
end
@inline function Base.:/(x::Twice64, y::Twice64)::Twice64
    r = x.value / y.value
    return _stands(r) ? Twice64(r) : _ieee(/, x, y)
end
@inline function Base.inv(x::Twice64)::Twice64
    r = inv(x.value)
    return _stands(r) ? Twice64(r) : _ieee(inv, x)
end
function Base.sqrt(x::Twice64)::Twice64
    _firstWord(x) < 0 && Base.Math.throw_complex_domainerror(:sqrt, x)
    r = sqrt(x.value)
    return _stands(r) ? Twice64(r) : _ieee(sqrt, x)
end
# xy + z with one rounding: the product and the sum in four words, which
# hold the product of two numbers of two exactly but for the fourth's
# rounding, brought back to two (the supplier has no fused multiply–add).
# A zero of finite operands that are not zero is the sum's own, xy and z
# cancelling to the last bit, which their first words alone do not (the
# rounding of a square that Kahan's determinant takes this way is zero
# for a number of one word): it is not IEEE's on the first words.
function Base.fma(x::Twice64, y::Twice64, z::Twice64)::Twice64
    r = Float64x2(Float64x4(x.value) * Float64x4(y.value) +
                  Float64x4(z.value))
    _stands(r) && return Twice64(r)
    cancelled = iszero(r._limbs[1]) && _stands(_firstWord(x)) &&
                _stands(_firstWord(y)) && _stands(_firstWord(z))
    return cancelled ? zero(Twice64) : _ieee(fma, x, y, z)
end
Base.abs(x::Twice64)::Twice64 = signbit(x) ? -x : x
Base.copysign(x::Twice64, y::Real)::Twice64 =
    signbit(x) == signbit(y) ? x : -x
Base.flipsign(x::Twice64, y::Real)::Twice64 = signbit(y) ? -x : x

# =============================================================================
# Comparison and the number's parts
# =============================================================================

Base.:(==)(x::Twice64, y::Twice64)::Bool = x.value == y.value
Base.:<(x::Twice64, y::Twice64)::Bool = x.value < y.value
Base.:<=(x::Twice64, y::Twice64)::Bool = x.value <= y.value
Base.isless(x::Twice64, y::Twice64)::Bool = isless(x.value, y.value)
# Equal as Float64s are: by the first words, a zero's sign with them, and
# the second words' values (a second word that is zero has no sign that
# counts); and hashed as the Float64 where the number is one.
Base.isequal(x::Twice64, y::Twice64)::Bool =
    isequal(_firstWord(x), _firstWord(y)) &&
    (isnan(x) || _words(x)[2] == _words(y)[2])
function Base.hash(x::Twice64, h::UInt)::UInt
    first, second = _words(x)
    return isnan(first) || iszero(second) ? hash(first, h) :
                                            hash(second, hash(first, h))
end

Base.isnan(x::Twice64)::Bool = isnan(_firstWord(x))
Base.isinf(x::Twice64)::Bool = isinf(_firstWord(x))
Base.isfinite(x::Twice64)::Bool = isfinite(_firstWord(x))
Base.iszero(x::Twice64)::Bool = iszero(_firstWord(x))
Base.signbit(x::Twice64)::Bool = signbit(_firstWord(x))
Base.isinteger(x::Twice64)::Bool = isfinite(x) && isinteger(x.value)

Base.zero(::Type{Twice64})::Twice64 = _onFirst(0.0)
Base.one(::Type{Twice64})::Twice64 = _onFirst(1.0)
Base.eps(::Type{Twice64})::Twice64 = Twice64(eps(Float64x2))
Base.floatmin(::Type{Twice64})::Twice64 = Twice64(floatmin(Float64x2))
Base.floatmax(::Type{Twice64})::Twice64 = Twice64(floatmax(Float64x2))
Base.typemax(::Type{Twice64})::Twice64 = _onFirst(Inf)
Base.typemin(::Type{Twice64})::Twice64 = _onFirst(-Inf)
Base.precision(::Type{Twice64}; base::Integer = 2)::Int =
    base == 2 ? precision(Float64x2) :
                floor(Int, precision(Float64x2) / log2(base))
Base.precision(::Twice64; base::Integer = 2)::Int = precision(Twice64; base)
Base.exponent(x::Twice64)::Int = exponent(_firstWord(x))
function Base.ldexp(x::Twice64, n::Integer)::Twice64
    r = ldexp(x.value, n)
    return _stands(r) ? Twice64(r) : _onFirst(ldexp(_firstWord(x), n))
end
Base.significand(x::Twice64)::Twice64 =
    isfinite(x) && !iszero(x) ? ldexp(x, -exponent(x)) : x
# x = f·2ᵉ on the first word's scale, as `exponent` reads it: ½ ≤ |f| < 1
# but for a number just under a power of two whose first word is the power,
# and f = ½ exactly for a power of two alone, which is what `ispow2` asks.
function Base.frexp(x::Twice64)::Tuple{Twice64, Int}
    (isfinite(x) && !iszero(x)) || return x, 0
    e = frexp(_firstWord(x))[2]
    return ldexp(x, -e), e
end
# The type's values are not at one spacing (any two Float64s that do not
# overlap are one): the next value steps the second word by its own.
Base.nextfloat(x::Twice64)::Twice64 =
    isfinite(x) ? Twice64(nextfloat(x.value)) :
                  _onFirst(nextfloat(_firstWord(x)))
Base.prevfloat(x::Twice64)::Twice64 =
    isfinite(x) ? Twice64(prevfloat(x.value)) :
                  _onFirst(prevfloat(_firstWord(x)))

for mode in (:Nearest, :ToZero, :Down, :Up)
    @eval function Base.round(x::Twice64,
                              mode::RoundingMode{$(QuoteNode(mode))})::Twice64
        r = round(x.value, mode)
        return _stands(r) ? Twice64(r) : _onFirst(round(_firstWord(x), mode))
    end
end

# =============================================================================
# Functions
# =============================================================================

for f in (:exp, :exp2, :exp10, :log, :log2, :log10)
    @eval function Base.$f(x::Twice64)::Twice64
        r = $f(x.value)
        return _stands(r) ? Twice64(r) : _ieee($f, x)
    end
end
# A power with an exponent that is a whole number is the product of that
# many factors, of the reciprocal for a negative one; any other goes
# through the logarithm.
Base.:^(x::Twice64, p::Integer)::Twice64 =
    p >= 0 ? Base.power_by_squaring(x, p) : Base.power_by_squaring(inv(x), -p)
function Base.:^(x::Twice64, y::Twice64)::Twice64
    isinteger(y) && abs(_firstWord(y)) < 2.0^53 && return x^Int(y)
    r = x.value^y.value
    return _stands(r) ? Twice64(r) : _ieee(^, x, y)
end

# The trigonometric functions, which the supplier does not have, through
# BigFloat at enough bits for the type's own.
_throughBig(f, x::Twice64...)::Twice64 =
    Twice64(setprecision(() -> f(map(BigFloat, x)...), BigFloat, 160))
for f in (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh,
          :sinpi, :cospi)
    @eval Base.$f(x::Twice64)::Twice64 = _throughBig($f, x)
end
Base.atan(y::Twice64, x::Twice64)::Twice64 = _throughBig(atan, y, x)
Base.sincos(x::Twice64)::NTuple{2, Twice64} = (sin(x), cos(x))

Random.rand(rng::AbstractRNG,
            ::Random.SamplerTrivial{Random.CloseOpen01{Twice64}})::Twice64 =
    Twice64(rand(rng, Float64x2))
Random.randn(rng::AbstractRNG, ::Type{Twice64})::Twice64 =
    Twice64(randn(rng, Float64x2))

Base.show(io::IO, x::Twice64)::Nothing =
    isfinite(x) ? print(io, x.value) : print(io, _firstWord(x))
