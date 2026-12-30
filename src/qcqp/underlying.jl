# The full dual's operations, in the underlying multipliers (developer notes
# §10, "Products for the full dual"): one multiplier per underlying
# constraint q_{f,i} of every family, where the Lagrangian's own multipliers
# are one per representative. At a moment's factor [x Y] the point errors
# e_f = E_f·1 are the penalized dual's gradient in them, and its Hessian is
# H̆ = ½JA_λ⁻¹Jᴴ for the Jacobian J of the errors in the factor. With
# ĝ_{f,i,k} the body of Q̂_{f,i}ẑₖ (ẑ₀ = (1, x), ẑₖ = (0, yₖ)), half the
# gradient of E_f[i, 1 + k] in the factor's column k, three operations give
# J without its matrix:
#
# - `underlyingQuadratic!`: Q(v) = Σ_f Σᵢ v_{f,i}q_{f,i}, whose homogeneous
#   product with [1 0; x Y] has the body [Σ v_{f,i}ĝ_{f,i,k}]ₖ = ½Jᴴv;
# - `errorsAlong!`: the derivative of E_f along a motion Z of the factor,
#   2 Re(ĝ_{f,i,k}ᴴzₖ), which is JZ column by column;
# - `gradientNorms!`: ‖ĝ_{f,i,k}‖², a quarter of the squared norms of J's
#   rows, column by column.
#
# The last two come from the family's own function where it has one, from
# the built-in structures' closed forms by their data (`_kernelData`), and
# otherwise from the family's point errors: the derivative by their
# polarization, the norms estimated from derivatives along random motions.

# The random motions that estimate a family's gradient norms without a
# closed form, and the seed they are drawn from.
const _GRADIENT_PROBES = 8
const _GRADIENT_PROBE_SEED = 0x9d2c5680

"""
    underlyingQuadratic!(L, v; workspace = 1)

The quadratic Q(v) = Σ_f Σᵢ v_{f,i} q_{f,i} of a direction `v` in the
underlying multipliers, one real vector per family (`v[f]`, of length n_f;
copied to the Lagrangian's device and taken in its precision): each family's
sum by its update function on a copy of its structure, a scalar constraint
by its weight, assembled as an evaluation slot is with the objective left
out, into storage that workspace `workspace` keeps, and returned.

Its operator is A_v = Σ v_{f,i}A_{f,i}, and its homogeneous product with the
moment's factor gives the columns of the full dual: the body of
`hMul(Q, lift(x, Y))` is [b_v − A_vx, −A_vY] = [Σ v_{f,i}ĝ_{f,i,k}]ₖ, half of
Jᴴv for the Jacobian J of the point errors in the factor (developer notes
§10, "Products for the full dual"). The next `underlyingQuadratic!` with the
same workspace overwrites it, and no other operation does; it reads no
multiplier, representative or compressed constraint.
"""
function underlyingQuadratic!(L::Lagrangian{T, RealT}, v::AbstractVector;
                              workspace::Integer = 1
                              )::Quadratic where {T, RealT}
    F = length(L.families)
    length(v) == F || throw(DimensionMismatch(
        "v holds $(length(v)) vectors; the Lagrangian has $F families"))
    scratch = _termStructure!(L.underlyingScratch, L, workspace)
    α = zeros(RealT, 1 + F)
    like = _deviceArray(L.objective)
    for (f, family) in enumerate(L.families)
        length(v[f]) == family.count || throw(DimensionMismatch(
            "v[$f] has length $(length(v[f])); family $f has " *
            "$(family.count) underlying constraints"))
        all(isfinite, v[f]) || throw(ArgumentError(
            "the direction must be finite"))
        if _isScalar(family)
            α[1 + f] = only(_onHost(v[f]))
        else
            r = _movedTo(like, v[f])
            _update!(family.data, scratch.copies[f],
                     eltype(r) === RealT ? r : RealT.(r))
            α[1 + f] = 1
        end
    end
    return weightedSum!(scratch.quadratic, α, scratch.plan)
end

"""
    errorsAlong!(dE, L, evalSlot, f, Z; workspace = 1, fields = nothing,
                 point = nothing)

The derivative of family f's point errors along a motion `Z` of the moment's
factor at a solved evaluation slot, into the real matrix `dE`
(n_f × (1 + K), on the Lagrangian's device):

    dE[i, 1 + k] = 2 Re(ĝ_{f,i,k}ᴴzₖ),   k = 0, …, K,

for Z = [z₀ z₁ … z_K] (n × (1 + K), on the Lagrangian's device), z₀ the
motion of x and zₖ that of the scaled field yₖ = μₖŷₖ, with ĝ_{f,i,k} the
body of Q̂_{f,i}ẑₖ: dE[i, 1] = 2 Re((b − A_{f,i}x)ᴴz₀) and
dE[i, 1 + k] = −2 Re(yₖᴴA_{f,i}zₖ). The point errors of the factor
[x Y] + tZ are E + t·dE + t²E_Z, with E_Z[i, 1 + k] = −zₖᴴA_{f,i}zₖ, so dE·1
is the derivative of e_f, the rows of JZ for the Jacobian J of the point
errors in the factor (developer notes §10, "Products for the full dual"):
with Z = A_λ⁻¹C for the columns C of [`underlyingQuadratic!`](@ref)'s
product at a direction v, the dE·1 of every family, stacked, is the full
dual's Hessian times v. With Z = [x Y] itself, dE is twice the errors'
quadratic and linear terms.

From the family's own `errorsAlong!` when it has one. In closed form for
the built-in structures, each entry to rounding relative to the terms it
sums: a `DiagonalFamily` and a `PointwiseFamily` from the coordinates, a
`ProductFamily` from the 2(1 + K) inner products aᴴx + α, aᴴyₖ and aᴴzₖ and
entrywise products, a `ScalarConstraint` from one product with Q̂. Otherwise
by the polarization of the family's point errors,
(E([x Y] + Z diag(t)) − E([x Y] − Z diag(t))) over 2t column by column with
tₖ the ratio of the factor's column norm to the motion's, which rounds at ε
times the constraints' terms at those factors.

`fields` (n × K′) and `point` (length n) take the place of the slot's scaled
fields and its x⊛, as for [`errors!`](@ref) (`dE` is then n_f × (1 + K′) and
`Z` n × (1 + K′)). Arguments on another device are copied over, and a `dE`
on another device receives a copy, each with a warning.

Without `f`, the derivative for every family at once, its rows family after
family, as [`errors!`](@ref) stacks them: J·Z, column by column, for the
Jacobian J of all the point errors.
"""
function errorsAlong!(dE::AbstractMatrix{<:Real}, L::Lagrangian,
                      evalSlot::Integer, f::Integer, Z::AbstractMatrix;
                      workspace::Integer = 1,
                      fields::Union{Nothing, AbstractMatrix} = nothing,
                      point::Union{Nothing, AbstractVector} = nothing
                      )::AbstractMatrix
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    size(dE) == (family.count, 1 + columns) || throw(DimensionMismatch(
        "dE has size $(size(dE)); family $f's point errors are " *
        "$(family.count) × $(1 + columns)"))
    size(Z) == (L.objective.n, 1 + columns) || throw(DimensionMismatch(
        "Z has size $(size(Z)); a motion of the factor is " *
        "$(L.objective.n) × $(1 + columns)"))
    _needStage(L, evalSlot, :solved, "errorsAlong!")
    return _familyOperation!(dE, L, s, f, ws, fields, point, "errorsAlong!",
                             "dE", "derivative") do out, x, Y
        Zf = _familyRows(L, f, _matchDevice(s.x, Z, "errorsAlong!", "Z"), ws,
                         :familyZ)
        _familyErrorsAlong!(out, family, x, Y, Zf, ws)
    end
end

function errorsAlong!(dE::AbstractMatrix{<:Real}, L::Lagrangian,
                      evalSlot::Integer, Z::AbstractMatrix;
                      workspace::Integer = 1,
                      fields::Union{Nothing, AbstractMatrix} = nothing,
                      point::Union{Nothing, AbstractVector} = nothing
                      )::AbstractMatrix
    Z = _matchDevice(_evalSlot(L, evalSlot).x, Z, "errorsAlong!", "Z")
    return _everyFamily!(dE, L, evalSlot, workspace, fields, point,
                         "errorsAlong!", "dE") do rows, f, fields, point
        errorsAlong!(rows, L, evalSlot, f, Z; workspace, fields, point)
    end
end

"""
    gradientNorms!(N, L, evalSlot, f; workspace = 1, fields = nothing,
                   point = nothing)

The squared norms of the gradients of family f's point errors in the
moment's factor at a solved evaluation slot, into the real matrix `N`
(n_f × (1 + K), on the Lagrangian's device):

    N[i, 1 + k] = ‖ĝ_{f,i,k}‖²,   k = 0, …, K,

with ĝ_{f,i,k} the body of Q̂_{f,i}ẑₖ, half the gradient of E[i, 1 + k] in
the factor's column k: ‖b − A_{f,i}x‖² and ‖A_{f,i}yₖ‖² (in the rows of a
mixed Lagrangian, where a real coordinate reads the real part). 4N·1 holds
the squared norms of the rows of the Jacobian J of [`errorsAlong!`](@ref),
so 2N·1 is the diagonal of ½JJᴴ, the Gauss–Newton matrix of the errors in
the factor (developer notes §10, "Products for the full dual").

From the family's own `gradientNorms!` when it has one, and in closed form
for the built-in structures. Otherwise an estimate: the mean of
`errorsAlong!`'s squares over $(_GRADIENT_PROBES) Gaussian motions, drawn
from a fixed seed, which is unbiased and deviates from a norm by about a
half of it (a scale for a damping or a preconditioner, not a certificate).

`fields` and `point` as for [`errors!`](@ref); an `N` on another device
receives a copy, with a warning.

Without `f`, the norms for every family at once, its rows family after
family, as [`errors!`](@ref) stacks them.
"""
function gradientNorms!(N::AbstractMatrix{<:Real}, L::Lagrangian,
                        evalSlot::Integer, f::Integer;
                        workspace::Integer = 1,
                        fields::Union{Nothing, AbstractMatrix} = nothing,
                        point::Union{Nothing, AbstractVector} = nothing
                        )::AbstractMatrix
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    family = _family(L, f)
    columns = fields === nothing ? length(L.μ) : size(fields, 2)
    size(N) == (family.count, 1 + columns) || throw(DimensionMismatch(
        "N has size $(size(N)); family $f's point errors are " *
        "$(family.count) × $(1 + columns)"))
    _needStage(L, evalSlot, :solved, "gradientNorms!")
    return _familyOperation!(N, L, s, f, ws, fields, point, "gradientNorms!",
                             "N", "norms") do out, x, Y
        _familyGradientNorms!(out, family, x, Y, ws)
    end
end

function gradientNorms!(N::AbstractMatrix{<:Real}, L::Lagrangian,
                        evalSlot::Integer; workspace::Integer = 1,
                        fields::Union{Nothing, AbstractMatrix} = nothing,
                        point::Union{Nothing, AbstractVector} = nothing
                        )::AbstractMatrix
    return _everyFamily!(N, L, evalSlot, workspace, fields, point,
                         "gradientNorms!", "N") do rows, f, fields, point
        gradientNorms!(rows, L, evalSlot, f; workspace, fields, point)
    end
end

# =============================================================================
# Helpers
# =============================================================================

# What four of a family's operations at a slot share once their arguments
# are checked (errors!, pairings!, errorsAlong! and gradientNorms!): the
# factor that the operation reads (`_givenFactor`) on the rows of the
# family's blocks, the kernel `kernel!(out, x, Y)`, which returns its
# output, and, where the caller's array `out` (which the messages call
# `name`) is on another device than the Lagrangian, the result formed on
# the Lagrangian's and copied, with a warning.
function _familyOperation!(kernel!, out::AbstractArray, L::Lagrangian,
                           s::_EvalSlot, f::Integer, workspace::Workspace,
                           fields, point, operation::String, name::String,
                           what::String)::AbstractArray
    x, Y = _givenFactor(L, s, workspace, fields, point, operation)
    x, Y = _familyRows(L, f, x, Y, workspace)
    _sameDevice(out, s.x) && return kernel!(out, x, Y)
    plural = what == "derivative" ? "is" : "are"
    _warnDeviceCopy(
        operation,
        "$name is on $(_deviceName(out)) but the Lagrangian is on " *
        "$(_deviceName(s.x)), so the $what $plural formed there and copied")
    inner = kernel!(similar(s.x, eltype(out), size(out)), x, Y)
    copyto!(out, _onDeviceOf(out, inner))
    return out
end

# One of those four operations for every family at once: `out` (which the
# messages call `name`) holds the rows of all the families' underlying
# constraints along its first dimension, family after family, n_f of family
# f, as the full dual's vectors are laid out. `operation!(rows, f, fields,
# point)` is family f's own call, into an array of its n_f rows on the
# Lagrangian's device (the workspace's), which is then copied to its rows
# of `out`: so each family's rows are its own call's to the bit, and a
# caller whose algebra is elsewhere moves one array where it moved one a
# family. `fields` and `point` are brought to the Lagrangian's device once;
# an `out` on another device receives the copies, with a warning.
function _everyFamily!(operation!, out::AbstractArray, L::Lagrangian,
                       evalSlot::Integer, workspace::Integer, fields, point,
                       operation::String, name::String)::AbstractArray
    s = _evalSlot(L, evalSlot)
    ws = _workspace(L, workspace)
    counts = [family.count for family in L.families]
    size(out, 1) == sum(counts) || throw(DimensionMismatch(
        "$name has $(size(out, 1)) rows; the families have " *
        "$(sum(counts)) underlying constraints in all"))
    fields = _matchDevice(s.x, fields, operation, "fields")
    point = _matchDevice(s.x, point, operation, "point")
    same = _sameDevice(out, s.x)
    same || _warnDeviceCopy(
        operation,
        "$name is on $(_deviceName(out)) but the Lagrangian is on " *
        "$(_deviceName(s.x)), so each family's rows are formed there and " *
        "copied")
    offset = 0
    for (f, count) in enumerate(counts)
        rows = _scratch(ws, (:everyFamily, f), s.x, eltype(out), count,
                        Base.tail(size(out))...)
        # (zeros, as a caller's own array would hold: a family's function
        # that leaves an entry unwritten then leaves no earlier call's)
        fill!(rows, 0)
        operation!(rows, f, fields, point)
        selectdim(out, 1, offset+1:offset+count) .=
            same ? rows : _onDeviceOf(out, rows)
        offset += count
    end
    return out
end

# The factor an operation reads at a slot: the slot's x⊛ and scaled fields,
# or the caller's `point` and `fields` in their place, checked and on the
# Lagrangian's device (as errors! takes them; an operation that checks its
# own arguments between them, as errors! does, has checked them before).
function _givenFactor(L::Lagrangian, s::_EvalSlot, workspace::Workspace,
                      fields, point, operation::String
                      )::Tuple{AbstractVector, AbstractMatrix}
    _checkGivenFields(L, fields)
    _checkGivenPoint(L, point)
    Y = fields === nothing ? _scaledFields(L, s, workspace) :
                             _matchDevice(s.x, fields, operation, "fields")
    x = point === nothing ? s.x :
                            _matchDevice(s.x, point, operation, "point")
    return x, Y
end

# The checks of `fields` (n rows) and `point` (length n) given in the place
# of a slot's scaled fields and its x⊛; nothing stands for the slot's own.
function _checkGivenFields(L::Lagrangian, fields)::Nothing
    n = L.objective.n
    fields === nothing || size(fields, 1) == n || throw(DimensionMismatch(
        "fields has $(size(fields, 1)) rows; expected n = $n"))
    return nothing
end
function _checkGivenPoint(L::Lagrangian, point)::Nothing
    n = L.objective.n
    point === nothing || length(point) == n || throw(DimensionMismatch(
        "point has length $(length(point)); expected n = $n"))
    return nothing
end

# Family f's derivative of the point errors along Z, at the rows x, Y and Z
# of its blocks: its own function, and otherwise the closed form or the
# polarization (`_errorsAlong!`, by the structure's data, `_kernelData`).
function _familyErrorsAlong!(dE::AbstractMatrix, family::ConstraintFamily,
                             x::AbstractVector, Y::AbstractMatrix,
                             Z::AbstractMatrix,
                             workspace::Workspace)::AbstractMatrix
    own = family.errorsAlong!
    own === nothing || return (own(dE, x, Y, Z); dE)
    return _errorsAlong!(dE, _kernelData(family), family, x, Y, Z,
                         workspace)
end

# Family f's gradient norms at the rows x and Y of its blocks: its own
# function, and otherwise the closed form or the estimate
# (`_gradientNorms!`, by the structure's data).
function _familyGradientNorms!(N::AbstractMatrix, family::ConstraintFamily,
                               x::AbstractVector, Y::AbstractMatrix,
                               workspace::Workspace)::AbstractMatrix
    own = family.gradientNorms!
    own === nothing || return (own(N, x, Y); N)
    return _gradientNorms!(N, _kernelData(family), family, x, Y, workspace)
end

# DiagonalFamily: ĝᵢ,₀ = (b₀ᵢ − d₀ᵢxᵢ)eᵢ and ĝᵢ,ₖ = −d₀ᵢyₖᵢeᵢ.
function _errorsAlong!(dE::AbstractMatrix, data::_DiagonalData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    (; b₀, d₀) = data
    K = size(Y, 2)
    view(dE, :, 1) .= 2 .* real.(conj.(b₀ .- d₀ .* x) .* view(Z, :, 1))
    K > 0 && (view(dE, :, 2:1+K) .=
        -2 .* d₀ .* real.(conj.(Y) .* view(Z, :, 2:1+K)))
    return dE
end

function _gradientNorms!(N::AbstractMatrix, data::_DiagonalData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    (; b₀, d₀) = data
    K = size(Y, 2)
    view(N, :, 1) .= abs2.(b₀ .- d₀ .* x)
    K > 0 && (view(N, :, 2:1+K) .= abs2.(d₀ .* Y))
    return N
end

# ProductFamily: qᵢ = Re[conj(uᵢ(ẑ))v(ẑ)] with uᵢ(ẑ) = sᵢzᵢ + tᵢz₀ (zᵢ on the
# written rows) and v(ẑ) = aᴴz + αz₀ (walls.jl, `_upperPairings!`), so along
# δẑ = (0, z) the derivative is Re[conj(uᵢ(ẑ))·aᴴz + conj(sᵢzᵢ)·v(ẑ)], and
# ĝᵢ,ₖ = ½[uᵢ(ẑₖ)·a + conj(sᵢ)v(ẑₖ)·e_{pᵢ}] with pᵢ the written row of
# constraint i: from the inner products aᴴx + α, aᴴyₖ and aᴴzₖ and entrywise
# products.
function _errorsAlong!(dE::AbstractMatrix, data::_ProductData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    (; s, t, a, α, rows) = data
    K = size(Y, 2)
    v₀ = _sumOf(_innerTerm, a, x) + α                    # aᴴx + α
    w = _columnSums(_innerTerm, a, Z)                    # aᴴzₖ, 1 × (1 + K)
    view(dE, :, 1) .= real.(conj.(s .* view(x, rows) .+ t) .* view(w, :, 1) .+
                            conj.(s .* view(Z, rows, 1)) .* v₀)
    K == 0 && return dE
    v = _columnSums(_innerTerm, a, Y)                    # aᴴyₖ, 1 × K
    view(dE, :, 2:1+K) .=
        real.(conj.(s .* view(Y, rows, :)) .* view(w, :, 2:1+K) .+
              conj.(s .* view(Z, rows, 2:1+K)) .* v)
    return dE
end

# ‖ĝ‖² = ¼[|u|²(‖a‖² − |a_p|²) + |u·a_p + conj(s)v|²]: the written row's
# entry of ĝ, where its two terms meet, and the rest of a apart, so that
# nothing cancels in the sum.
function _gradientNorms!(N::AbstractMatrix, data::_ProductData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    (; s, t, a, α, rows) = data
    K = size(Y, 2)
    a² = real(_sumOf(abs2, a))
    aₚ = view(a, rows)
    v₀ = _sumOf(_innerTerm, a, x) + α
    view(N, :, 1) .= (abs2.(s .* view(x, rows) .+ t) .*
                      max.(a² .- abs2.(aₚ), 0) .+
                      abs2.((s .* view(x, rows) .+ t) .* aₚ .+
                            conj.(s) .* v₀)) ./ 4
    K == 0 && return N
    v = _columnSums(_innerTerm, a, Y)
    W = view(Y, rows, :)
    view(N, :, 2:1+K) .= (abs2.(s .* W) .* max.(a² .- abs2.(aₚ), 0) .+
                          abs2.(s .* W .* aₚ .+ conj.(s) .* v)) ./ 4
    return N
end

# PointwiseFamily: along δẑ = (0, z) the derivative of qᵢ at the factor's
# column v is 2 Re(−vᴴAᵢz), plus 2 Re(Σ_b conj(b_{b,i})z_{b,i}) for the
# point's column, with vᴴAᵢz as in walls.jl (`_upperPairings!`); from the
# blocks' coordinates of [x Y] and of Z (gathered from the rows for a mixed
# family).
function _errorsAlong!(dE::AbstractMatrix, data::_PointwiseData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    (; B, D, pairs, Ξ) = data
    V = _pointwiseCoordinates(data, _factorColumns(x, Y, workspace))
    W = _pointwiseCoordinates(data, Z)
    block(A::AbstractMatrix, j::Integer)::AbstractMatrix =
        _pointwiseBlock(A, data, j)
    sums = fill!(workspaceArray(workspace, (:underlying, :pointwiseSums), Y,
                                promote_type(eltype(V), eltype(W), eltype(B),
                                             eltype(Ξ)), size(dE)...), 0)
    for b in axes(D, 2)
        sums .-= view(D, :, b) .* conj.(block(V, b)) .* block(W, b)
    end
    for (p, (a, b)) in enumerate(pairs)
        ξ = view(Ξ, :, p)
        sums .-= conj.(block(V, a)) .* ξ .* block(W, b) .+
                 conj.(block(V, b)) .* conj.(ξ) .* block(W, a)
    end
    for b in axes(B, 2)
        view(sums, :, 1) .+= conj.(view(B, :, b)) .* view(block(W, b), :, 1)
    end
    dE .= 2 .* real.(sums)
    return dE
end

# ĝᵢ,ₖ on block b's coordinate: −(Aᵢv)_b, with the linear part b_{b,i} added
# for the point's column, (Aᵢv)_b = d_{b,i}v_b + Σ ξ_{bc,i}v_c over the pairs
# (b, c) + Σ conj(ξ_{ab,i})v_a over the pairs (a, b); its squared magnitude,
# of its real part alone on a real block of a mixed family, summed over the
# blocks.
function _gradientNorms!(N::AbstractMatrix, data::_PointwiseData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    (; B, D, pairs, Ξ, layout) = data
    V = _pointwiseCoordinates(data, _factorColumns(x, Y, workspace))
    block(j::Integer)::AbstractMatrix = _pointwiseBlock(V, data, j)
    g = workspaceArray(workspace, (:underlying, :pointwiseGradient), Y,
                       promote_type(eltype(V), eltype(B), eltype(Ξ)),
                       size(N)...)
    fill!(N, 0)
    for b in axes(D, 2)
        g .= .-view(D, :, b) .* block(b)
        for (p, (k, l)) in enumerate(pairs)
            k == b && (g .-= view(Ξ, :, p) .* block(l))
            l == b && (g .-= conj.(view(Ξ, :, p)) .* block(k))
        end
        view(g, :, 1) .+= view(B, :, b)
        if isMixed(layout) && !_isComplexBlock(layout, b)
            N .+= abs2.(real.(g))
        else
            N .+= abs2.(g)
        end
    end
    return N
end

# ScalarConstraint: Ĝ = Q̂[1 0; x Y] by one product (hMul!), whose body's
# columns are the ĝₖ: their inner products with Z's columns and their norms.
function _errorsAlong!(dE::AbstractMatrix, data::_ScalarData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    Ĝ = _scalarColumns(data.q, x, Y, workspace)
    dE .= 2 .* real.(_columnSums(_innerTerm, Ĝ, Z))
    return dE
end

function _gradientNorms!(N::AbstractMatrix, data::_ScalarData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    Ĝ = _scalarColumns(data.q, x, Y, workspace)
    N .= _columnSums(abs2, Ĝ)
    return N
end

# LiftedFamily: a copy is the pairing of its two homogeneous columns ĥ_a and
# ĥ_b of the factor's column under Q̂ᵢ, so its derivative along δẑ = (0, z)
# is twice the pairing of the column with z (`_addLiftedPairings!`,
# src/qcqp/families/lifted.jl): for the complex lift, the real and imaginary
# parts of a complex copy's, each real-bilinear in the realified rows.
function _errorsAlong!(dE::AbstractMatrix, copies::_LiftedCopies, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    data = copies.data
    K = size(Y, 2)
    _addLiftedPairings!(fill!(view(dE, :, 1), 0), data,
                        _liftedColumns(data, x, 1),
                        _liftedColumns(data, view(Z, :, 1), 0))
    K > 0 && _addLiftedPairings!(fill!(view(dE, :, 2:1+K), 0), data,
                                 _liftedColumns(data, Y, 0),
                                 _liftedColumns(data, view(Z, :, 2:1+K), 0))
    dE .*= 2
    return dE
end

# With Q̂ᵢĥ = (τᵢ(ĥ), the entries βₖᵢ(ĥ) at coordinate i of the structure's
# blocks) (`_liftedTop!`, `_liftedBody!`), ĝᵢ is half of: τᵢ(ĥ_b) times the
# direction of ĥ_a on x and βₖᵢ(ĥ_b) on ĥ_a's blocks, and the same with a and
# b exchanged; for a field's column with itself, τᵢ(ĥ)w on x and βₖᵢ(ĥ) on
# y. The point's column has no direction: its blocks are x's own, where
# βₖᵢ(ĥ_b) meets τᵢ(ĥ_a)w, the two added before squaring and the rest of w
# apart, so that nothing cancels in the sum.
#
# For the complex lift the scalar xᴴw is antilinear, so a direction meets
# conj(τ): with 2S(ẑ, δẑ) = (w_aᴴζ)τ_b + ηᴴβ_b + conj(τ_a)(ζᴴw_b) + β_aᴴη′
# for δẑ = (0, ζ, η, η′), the real part's gradient is
# ½(conj(τ_b)w_a + conj(τ_a)w_b; β_b; β_a) and the imaginary part's
# ½(i(conj(τ_b)w_a − conj(τ_a)w_b); −iβ_b; iβ_a), the point's column's
# ½(β_b + conj(τ_a)w on x; β_a on y) and the same times −i, i
# (`_complexLiftedNorms!`); a field's column with itself, |τ|²‖w‖² + Σ|β|²,
# as for real data.
function _gradientNorms!(N::AbstractMatrix, copies::_LiftedCopies, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    data = copies.data
    K = size(Y, 2)
    S = promote_type(eltype(Y), eltype(data.c))
    data.complex && (S = complex(S))         # the coordinates of the rows
    scratch = ntuple(j -> workspaceArray(workspace, (:underlying, :lifted, j),
                                         Y, S, family.count, 1 + K), 3)
    _liftedNorms!(view(N, :, 1), data, _liftedColumns(data, x, 1),
                  map(A -> view(A, :, 1), scratch))
    K > 0 && _liftedNorms!(view(N, :, 2:1+K), data,
                           _liftedColumns(data, Y, 0),
                           map(A -> view(A, :, 2:1+K), scratch))
    return N
end

# RuleFamily: a point error is the pairing of the factor's column (1, x) or
# (0, yₖ) with itself under Q̂ᵢ, so its derivative along δẑ = (0, z) is
# twice the column's pairing with (0, z) (`_addRulePairing!`,
# src/qcqp/families/rule.jl), through the ports' values of [x Y] and of Z from
# one product with each port on both; and for a rule family's lifted
# copies, twice the pairing of the factor's column with z under a copy
# (`_addRuleLiftedPairings!`), as for a pointwise structure's.
function _errorsAlong!(dE::AbstractMatrix, data::_RuleData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    V, Vz = _portValues(data, (_withPoint(x, Y), Z))
    _addRulePairing!(fill!(dE, 0), data, 2, (t = _topRow(Y), V = V),
                     (t = zero(real(eltype(Z))), V = Vz))
    return dE
end

function _errorsAlong!(dE::AbstractMatrix,
                       copies::_LiftedCopies{<:_RuleLiftedData}, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    data = copies.data
    a, b = _ruleLiftedSides(data, _withPoint(x, Y), _topRow(Y))
    za, zb = _ruleLiftedSides(data, Z, zero(real(eltype(Z))))
    _addRuleLiftedPairings!(fill!(dE, 0), data.rule, (a, b), (za, zb))
    dE .*= 2
    return dE
end

# The body of Q̂ᵢĥ is bᵢt eᵢ − Mᵢᴴγ, Mᵢ the ports' rows at pixel i and γ the
# combinations its ports receive (`_ruleBody`), spread over the rule's
# pixels: ‖ĝᵢ‖² of a rule family is its squared norm, |bᵢt − s|² at pixel i
# and ‖Mᵢᴴγ‖² − |s|² elsewhere, from the Gram Gᵢ = MᵢMᵢᴴ of the ports' rows
# (s = (Gᵢγ)₁, ‖Mᵢᴴγ‖² = γᴴGᵢγ). A rule family's lifted copies have the
# pointwise structure's forms with these bodies: |τ|²‖w‖² + ‖β‖² for a
# field's column with itself, ¼(|τ_b w + τ_a w′|² + ‖β_a‖² + ‖β_b‖²) for
# two fields', and for the point's column, whose base block of x meets the
# field's body, ¼(|τ_a|²‖w_E‖² + ‖τ_a w_F + β_b‖² + ‖β_a‖²), w_E the rows of
# w before the block and ‖τ_a w_F + β_b‖² from the Gram and the ports'
# values of w_F (`_ruleLiftedNorms!`).
function _gradientNorms!(N::AbstractMatrix, data::_RuleData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    _ruleBodyNorms!(N, data, _ruleSide(data, _withPoint(x, Y), _topRow(Y)))
    return N
end

function _gradientNorms!(N::AbstractMatrix,
                         copies::_LiftedCopies{<:_RuleLiftedData}, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    data = copies.data
    _ruleLiftedNorms!(N, data,
                      _ruleLiftedSides(data, _withPoint(x, Y), _topRow(Y))...)
    return N
end

# DefinitionFamily: q̂ᵢ(ẑ) = Re[conj(z₀)ηᵢ − conj(ξᵢ)(wᵀξ)], so along
# δẑ = (0, ζ, θ) the derivative is Re[conj(z₀)θᵢ − conj(ξᵢ)(wᵀζ)
# − conj(ζᵢ)(wᵀξ)], and ĝᵢ = ½[z₀eᵢ on y; −(ξᵢw + (wᵀξ)eᵢ) on x]. For the
# complex lift, q̂ᵢ(ẑ) = z₀ηᵢ − ξᵢ(ξᴴw), its derivative z₀θᵢ − ξᵢ(ζᴴw)
# − ζᵢ(ξᴴw), real parts in the rows 1:n and imaginary parts in n+1:2n.
function _errorsAlong!(dE::AbstractMatrix, data::_DefinitionData, family,
                       x::AbstractVector, Y::AbstractMatrix,
                       Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    w = data.w
    nx, K = length(w), size(Y, 2)
    ζ = view(Z, 1:nx, :)
    if data.complex
        re, im = 1:nx, nx+1:2nx
        s = _columnSums(_innerTerm, ζ, w)               # ζₖᴴw, 1 × (1 + K)
        ξ₀, θ = view(x, 1:nx), view(Z, nx+1:2nx, 1)
        t₀ = _sumOf(_innerTerm, ξ₀, w)                   # xᴴw
        view(dE, re, 1) .= real.(θ .- ξ₀ .* view(s, :, 1) .-
                                 view(ζ, :, 1) .* t₀)
        view(dE, im, 1) .= imag.(θ .- ξ₀ .* view(s, :, 1) .-
                                 view(ζ, :, 1) .* t₀)
        K == 0 && return dE
        ξ = view(Y, 1:nx, :)
        t = _columnSums(_innerTerm, ξ, w)                # ξₖᴴw, 1 × K
        view(dE, re, 2:1+K) .= .-real.(ξ .* view(s, :, 2:1+K) .+
                                       view(ζ, :, 2:1+K) .* t)
        view(dE, im, 2:1+K) .= .-imag.(ξ .* view(s, :, 2:1+K) .+
                                       view(ζ, :, 2:1+K) .* t)
        return dE
    end
    s = _columnSums(_innerTerm, w, ζ)                    # wᵀζₖ, 1 × (1 + K)
    t₀ = _sumOf(_innerTerm, w, view(x, 1:nx))            # wᵀx
    view(dE, :, 1) .= real.(view(Z, nx+1:2nx, 1) .-
                            conj.(view(x, 1:nx)) .* view(s, :, 1) .-
                            conj.(view(ζ, :, 1)) .* t₀)
    K == 0 && return dE
    ξ = view(Y, 1:nx, :)
    t = _columnSums(_innerTerm, w, ξ)                    # wᵀξₖ, 1 × K
    view(dE, :, 2:1+K) .= .-real.(conj.(ξ) .* view(s, :, 2:1+K) .+
                                  conj.(view(ζ, :, 2:1+K)) .* t)
    return dE
end

# ‖ĝᵢ‖² = ¼[|z₀|² + |ξᵢ|²(‖w‖² − wᵢ²) + |ξᵢwᵢ + wᵀξ|²]: coordinate i of x,
# where the two terms of ĝᵢ meet, and the rest of w apart. For the complex
# lift the real part's gradient is ½[z₀eᵢ on y; −(ξᵢw + (wᴴξ)eᵢ) on x] and
# the imaginary part's ½[iz₀eᵢ; i(ξᵢw − (wᴴξ)eᵢ)], so the real parts' rows
# have the same form, with |wᵢ|², and the imaginary parts' |ξᵢwᵢ − wᴴξ|².
function _gradientNorms!(N::AbstractMatrix, data::_DefinitionData, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    w = data.w
    nx, K = length(w), size(Y, 2)
    w² = real(_sumOf(abs2, w))
    ξ₀ = view(x, 1:nx)
    t₀ = _sumOf(_innerTerm, w, ξ₀)
    re = data.complex ? (1:nx) : (:)
    view(N, re, 1) .= (1 .+ abs2.(ξ₀) .* max.(w² .- abs2.(w), 0) .+
                       abs2.(ξ₀ .* w .+ t₀)) ./ 4
    data.complex &&
        (view(N, nx+1:2nx, 1) .= (1 .+ abs2.(ξ₀) .* max.(w² .- abs2.(w), 0) .+
                                  abs2.(ξ₀ .* w .- t₀)) ./ 4)
    K == 0 && return N
    ξ = view(Y, 1:nx, :)
    t = _columnSums(_innerTerm, w, ξ)
    view(N, re, 2:1+K) .= (abs2.(ξ) .* max.(w² .- abs2.(w), 0) .+
                           abs2.(ξ .* w .+ t)) ./ 4
    data.complex &&
        (view(N, nx+1:2nx, 2:1+K) .= (abs2.(ξ) .* max.(w² .- abs2.(w), 0) .+
                                      abs2.(ξ .* w .- t)) ./ 4)
    return N
end

# Any other family: the polarization of its point errors. The errors of the
# factor [x Y] ± Z diag(t) differ by 2t·dE column by column, exactly, the
# errors being quadratic in the factor; tₖ is the ratio of the factor's
# column norm to the motion's (1 where either is zero), at which the terms
# of both evaluations are those of the factor, so each entry rounds at ε
# times the constraints' terms there (developer notes §10).
function _errorsAlong!(dE::AbstractMatrix, data, family, x::AbstractVector,
                       Y::AbstractMatrix, Z::AbstractMatrix,
                       workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    RealT = real(eltype(Y))
    factorNorms = [sqrt(RealT(real(_sumOf(abs2, x))));
                   RealT.(_columnNorms(Y))]
    motionNorms = RealT.(_columnNorms(Z))
    t = [ν > 0 && ζ > 0 ? ν / ζ : one(RealT)
         for (ν, ζ) in zip(factorNorms, motionNorms)]
    S = promote_type(eltype(x), eltype(Y), eltype(Z))
    point = workspaceArray(workspace, (:underlying, :shiftedPoint), Y, S,
                           length(x))
    fields = workspaceArray(workspace, (:underlying, :shiftedFields), Y, S,
                            size(Y)...)
    above = workspaceArray(workspace, (:underlying, :shiftedErrors, 1), Y,
                           eltype(dE), size(dE)...)
    below = workspaceArray(workspace, (:underlying, :shiftedErrors, 2), Y,
                           eltype(dE), size(dE)...)
    steps = _deviceRow(Y, t[2:end])
    point .= x .+ t[1] .* view(Z, :, 1)
    fields .= Y .+ view(Z, :, 2:1+K) .* steps
    _errors!(data, above, point, fields)
    point .= x .- t[1] .* view(Z, :, 1)
    fields .= Y .- view(Z, :, 2:1+K) .* steps
    _errors!(data, below, point, fields)
    dE .= (above .- below) ./ _deviceRow(Y, 2 .* t)
    return dE
end

# Any other family: the norms estimated from the derivatives along Gaussian
# motions ω (standard normal entries, complex ones for complex vectors), for
# which the mean of Re(ĝᴴω)² is ‖ĝ‖² (half of it for the complex ones): the
# mean of (dE/2)² over the probes, twice it for complex vectors, with a
# relative deviation of √(2/probes) at most. Gaussian and not random signs,
# which give the same mean but exactly zero wherever the signs agree on the
# coordinates a constraint differences, one time in 2^probes.
function _gradientNorms!(N::AbstractMatrix, data, family,
                         x::AbstractVector, Y::AbstractMatrix,
                         workspace::Workspace)::AbstractMatrix
    S = promote_type(eltype(x), eltype(Y))
    rng = Xoshiro(_GRADIENT_PROBE_SEED)
    dE = workspaceArray(workspace, (:underlying, :probeErrors), Y, eltype(N),
                        size(N)...)
    Ω = workspaceArray(workspace, (:underlying, :probe), Y, S, length(x),
                       size(N, 2))
    fill!(N, 0)
    for _ in 1:_GRADIENT_PROBES
        copyto!(Ω, _onDeviceOf(Ω, _randomMotions(rng, S, size(Ω)...)))
        _familyErrorsAlong!(dE, family, x, Y, Ω, workspace)
        N .+= abs2.(dE)
    end
    N .*= real(eltype(N))(S <: Complex ? 2 : 1) / (4 * _GRADIENT_PROBES)
    return N
end

# The factor's columns [x Y] as one matrix, in the workspace.
function _factorColumns(x::AbstractVector, Y::AbstractMatrix,
                        workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    columns = workspaceArray(workspace, (:underlying, :factorColumns), Y,
                             promote_type(eltype(x), eltype(Y)), length(x),
                             1 + K)
    view(columns, :, 1) .= x
    view(columns, :, 2:1+K) .= Y
    return columns
end

# The body of Q̂[1 0; x Y] for a scalar constraint's quadratic, n × (1 + K),
# in the workspace: its columns are ĝ₀ = b − Ax and ĝₖ = −Ayₖ.
function _scalarColumns(q::Quadratic, x::AbstractVector, Y::AbstractMatrix,
                        workspace::Workspace)::AbstractMatrix
    K = size(Y, 2)
    T = promote_type(eltype(q), eltype(x), eltype(Y))
    top = fill!(workspaceArray(workspace, (:underlying, :scalarTop), Y, T,
                               1 + K), 0)
    fill!(view(top, 1:1), 1)
    body = workspaceArray(workspace, (:underlying, :scalarBody), Y, T,
                          length(x), 1 + K)
    view(body, :, 1) .= x
    view(body, :, 2:1+K) .= Y
    Ĝ = Lifted(workspaceArray(workspace, (:underlying, :scalarProductTop), Y,
                              T, 1 + K),
               workspaceArray(workspace, (:underlying, :scalarProduct), Y, T,
                              length(x), 1 + K))
    hMul!(Ĝ, q, Lifted(top, body))
    return Ĝ.body
end

# Gaussian motions on the host, n × m: standard normal entries, complex ones
# (of unit variance) for a complex type, drawn in Float64 so that every
# precision sees the same.
(_randomMotions(rng, ::Type{S}, n::Integer, m::Integer)::Matrix{S}) where {S} =
    S.(randn(rng, S <: Complex ? ComplexF64 : Float64, n, m))
