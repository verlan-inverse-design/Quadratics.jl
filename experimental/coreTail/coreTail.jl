# The tail where cores cancel on a column that leaves the basis, and two
# ways of closing it: asked of the fan-out study by the session on the
# solve (2026-12-28), with its reproducer `coreLeaves.jl` (Quadratics'
# `claude/basis-by-distance` at `8fbb901`, experimental/familyForms). The
# cause is theirs: `_projectedOff` (src/solve/columnBasis.jl) keeps what the
# rounding of a folded column's coefficients lost, `lowr`, only above a cut,
# 100 ε times `_leftRounding` times the column's size, so that an exact
# coefficient (a copy's 1) has no noise beside it.
#
# Nothing under `src/` is changed: the package's own text of
# `_projectedOff` is read from the source of the package in use, the lines
# that form `lowr` are replaced, and the function is defined again in the
# running session. The script stops if those lines are not as they were at
# `8fbb901` (they are the same on `main` at `29b1252`).
#
#     julia --project=ENV experimental/coreTail/coreTail.jl CORELEAVES \
#         [--lowr=asIs|noted|cut:F|remainder] [--seeds=A:B] \
#         [--type=Float64|Float32] SET...
#
# CORELEAVES is the path of `coreLeaves.jl`, whose programs these are. The
# package is whichever ENV has: `main`'s order of the columns, or the
# branch's by distance. `--lowr` says how `lowr` is formed:
#
# - `asIs`: the package as it is, nothing defined again;
# - `noted`: as it is, and every lost part that the cut drops on a column
#   that leaves is noted (the same arithmetic);
# - `cut:F`: the cut for `lowr` alone at F times today's (`cut:0.01` is ε
#   times `_leftRounding`; `cut:0` is no cut);
# - `remainder`: `lowr` from the remainder of the rounded coefficients,
#   formed without rounding: for the columns that leave,
#   `_remainders(U, basis, lost, J[gone], K, r[:, gone])`, its two parts
#   summed, then the coefficients of its products with the columns taken,
#   and no cut (it stays zero where r is zero);
# - `whereInexact[:B]`: the remainder for those columns alone that leave
#   with a coefficient that is not exact by its bits, and `lowr` as it is
#   (zero) for the others. A coefficient is taken for exact where the last
#   B bits of its mantissa are zero (half the mantissa without `:B`) and
#   the cut dropped what the correction had beside it: a copy's 1 and a
#   sum's ±1 are, the rounding of −8/287 is not (Sean's question of
#   2026-12-28: whether the entries' exactness says where the remainder is
#   needed).
#
# The sets:
#
# - `tails`: coreLeaves.jl's `tails` on the seeds A:B (1:30000), in Float64
#   (its lines there, with the type before them) or as `--type` says, then
#   every form off by more than 100 ε with its cause (`kindOf`), the
#   dependence on the basis by the basis's condition number, and with
#   `noted` what the cut dropped;
# - `seed`: coreLeaves.jl's `seed N` for every seed of A:B, as `--lowr`
#   forms it;
# - `summary`: coreLeaves.jl's `summary`, in Float64 and Float32 (seeds
#   1:3000 unless given);
# - `protected`: what the cut protects. Programs of generic 53-bit entries
#   whose last column is a copy of another or the exact sum of the first
#   two, on columns kept with `outside` of their length outside the others
#   (1/8 is the least that the rule keeps), with a core of 2⁴⁰ that leaves
#   2¹⁰: the form's distance from the stored quadratic;
# - `cost`: what `remainder` costs. Quadratics of whole-number columns, a
#   quarter of them sums of two others or combinations of all the others,
#   at 10⁴ to 10⁶ rows and 4 to 96 columns (`--rows=`, `--columns=`):
#   `solve(q)` as it is and with `remainder`, the seconds of its
#   `_remainders` in that solve, and those of the correction that is there
#   today. Alone on the machine, four threads.
using Quadratics, LinearAlgebra, Random, Printf

# =============================================================================
# The arguments, and coreLeaves.jl without its last line
# =============================================================================

function option(name::String, default::String)::String
    for argument in ARGS
        startswith(argument, "--$name=") && return split(argument, "=")[2]
    end
    return default
end
const PLAIN = filter(a -> !startswith(a, "--"), ARGS)
isempty(PLAIN) && error("the path of coreLeaves.jl comes first")
const CORE_LEAVES = PLAIN[1]
const SETS = PLAIN[2:end]
const LOWR = option("lowr", "asIs")
const SEEDS = option("seeds", "")
const TYPE = Dict("Float64" => Float64,
                  "Float32" => Float32)[option("type", "Float64")]

let text = rstrip(read(CORE_LEAVES, String))
    endswith(text, "main(ARGS)") ||
        error("coreLeaves.jl does not end with its call of main")
    include_string(Main, text[1:end-length("main(ARGS)")], CORE_LEAVES)
end

# =============================================================================
# `_projectedOff` defined again
# =============================================================================

const SOURCE = joinpath(pkgdir(Quadratics), "src", "solve", "columnBasis.jl")
# The lines that form lowr, as they are, and the line after which the
# columns that leave are known.
const AS_IT_IS = """
    lowr = withoutSmall!(one(real(T)) .* T.(_extended(real(T)) do
        X.(first_) .+ X.(more) .- X.(r)
    end), small)
"""
const GONE_LINE = """
    gone = off .<= eps(real(T)) .* rounding .* max.(given[own[J]], largest)
"""
const LEFT_LINE = """
    left, rounding = _leftOver(U, basis, lost, J, K[on], first_[on, :], norms)
"""
const LAST_LINE = "    return r, gone, lowr\n"

# The package's text of `_projectedOff`, with `lowr` formed as `how` says.
function projectedOff(how::String)::String
    source = read(SOURCE, String)
    start = first(findfirst("function _projectedOff(", source))
    text = source[start:last(findnext("\nend\n", source, start))]
    for lines in (AS_IT_IS, GONE_LINE, LEFT_LINE, LAST_LINE)
        count(lines, text) == 1 ||
            error("_projectedOff is not as it was: ", strip(lines))
    end
    if how == "noted"
        text = replace(text, AS_IT_IS => """
    full = one(real(T)) .* T.(_extended(real(T)) do
        X.(first_) .+ X.(more) .- X.(r)
    end)
    lowr = withoutSmall!(copy(full), small)
""")
        return replace(text, LAST_LINE => """
    _TAIL_NOTE[](full, lowr, r, gone, norms[K], small)
""" * LAST_LINE)
    elseif startswith(how, "cut:")
        factor = parse(Float64, how[5:end])
        return replace(text, AS_IT_IS => """
    lowr = withoutSmall!(one(real(T)) .* T.(_extended(real(T)) do
        X.(first_) .+ X.(more) .- X.(r)
    end), small .* $factor)
""")
    elseif how == "remainder"
        text = replace(text, AS_IT_IS => "    lowr = zeros(T, size(r)...)\n")
        text = replace(text, LEFT_LINE => """
    startedLeft = time_ns()
""" * LEFT_LINE * """
    _TAIL_LEFT[] += (time_ns() - startedLeft) / 1e9
""")
        return replace(text, GONE_LINE => GONE_LINE * """
    if any(gone)
        started = time_ns()
        high, low = _remainders(U, basis, lost, J[gone], K, r[:, gone])
        products = zeros(T, length(K), length(J))
        products[:, gone] .= view(_productsWith(U, own, basis.rest,
                                                basis.rests, high .+ low),
                                  K, :)
        lowr = coefficients(products)
        _TAIL_SECONDS[] += (time_ns() - started) / 1e9
    end
""")
    elseif startswith(how, "whereInexact")
        bits = length(how) > 12 ? parse(Int, how[14:end]) : -1
        text = replace(text, LEFT_LINE => """
    startedLeft = time_ns()
""" * LEFT_LINE * """
    _TAIL_LEFT[] += (time_ns() - startedLeft) / 1e9
""")
        return replace(text, GONE_LINE => GONE_LINE * """
    # The remainder for the columns that leave with a coefficient that is
    # not exact by its bits: one whose mantissa is not short, or whose lost
    # part the cut kept. The others keep lowr as it is, zero.
    zeroBits = $bits < 0 ? precision(real(T)) ÷ 2 : $bits
    shortReal(x::Real)::Bool =
        iszero(x) || isinteger(ldexp(significand(abs(x)),
                                     precision(x) - 1 - zeroBits))
    short(x)::Bool = shortReal(real(x)) && shortReal(imag(x))
    needs = [gone[p] && any(a -> !iszero(r[a, p]) &&
                                 (!short(r[a, p]) || !iszero(lowr[a, p])),
                            eachindex(K)) for p in eachindex(J)]
    _TAIL_COLUMNS .+= (count(gone), count(needs))
    if any(needs)
        started = time_ns()
        high, low = _remainders(U, basis, lost, J[needs], K, r[:, needs])
        products = zeros(T, length(K), length(J))
        products[:, needs] .= view(_productsWith(U, own, basis.rest,
                                                 basis.rests, high .+ low),
                                   K, :)
        lowr[:, needs] .= view(coefficients(products), :, needs)
        _TAIL_SECONDS[] += (time_ns() - started) / 1e9
    end
""")
    end
    error("unknown --lowr: $how")
end

# What the cut dropped on the columns that leave, of one program. A lost
# part is counted by its size in units of the cut that dropped it (a
# coefficient's lost part times its column's size, over the folded
# column's `small`): how many were kept; how many dropped at a tenth of the
# cut or more, at a hundredth to a tenth, at a thousandth to a hundredth,
# and below (the correction's own noise beside an exact coefficient is
# there); and of the largest one dropped its size in the cut's units, the
# part itself, and its coefficient. And what the coefficients' sizes let
# expect: a lost part is anywhere up to half the coefficient's last place,
# so one of a coefficient r on a column of size s is dropped with
# probability `small` over ε|r|s/2 (1 at most); `inexact` counts the parts
# that are no noise (more than a millionth of half the last place), and
# `expected` sums that probability over them.
# (The counts are copied out as a vector: `Tuple` of a vector in a constant
# is folded when its reader is compiled, on Julia 1.10 and 1.13 alike.)
const NOTED = (kept_ = Ref(0), dropped = zeros(Int, 4), largest = Ref(0.0),
               part = Ref(0.0), coefficient = Ref(0.0), inexact = Ref(0),
               expected = Ref(0.0))
function note(full::Matrix, lowr::Matrix, r::Matrix,
              gone::AbstractVector{Bool}, sizes::Vector,
              small::Vector)::Nothing
    there = .!iszero.(r) .& transpose(gone) .& .!iszero.(full)
    wasDropped = there .& iszero.(lowr)
    inCuts = Float64.(abs.(full) .* sizes ./ transpose(small)) .* wasDropped
    NOTED.kept_[] += count(there .& .!wasDropped)
    NOTED.dropped .+= (count(>=(0.1), inCuts),
                       count(x -> 0.01 <= x < 0.1, inCuts),
                       count(x -> 0.001 <= x < 0.01, inCuts),
                       count(x -> 0 < x < 0.001, inCuts))
    halves = Float64.(eps.(abs.(r)) ./ 2)
    inexact = there .& (abs.(full) .> 1e-6 .* halves)
    NOTED.inexact[] += count(inexact)
    NOTED.expected[] += sum(ifelse.(inexact,
                                    min.(1, transpose(Float64.(small)) ./
                                            (halves .* sizes)), 0.0))
    largest, at = findmax(inCuts)
    if largest > NOTED.largest[]
        NOTED.largest[], NOTED.part[] = largest, abs(full[at])
        NOTED.coefficient[] = abs(r[at])
    end
    return nothing
end
function takeNotes!()::NamedTuple
    taken = (; kept_ = NOTED.kept_[], dropped = copy(NOTED.dropped),
             largest = NOTED.largest[], part = NOTED.part[],
             coefficient = NOTED.coefficient[], inexact = NOTED.inexact[],
             expected = NOTED.expected[])
    NOTED.kept_[] = NOTED.inexact[] = 0
    NOTED.expected[] = 0.0
    NOTED.dropped .= 0
    NOTED.largest[] = NOTED.part[] = NOTED.coefficient[] = 0.0
    return taken
end

Core.eval(Quadratics, :(const _TAIL_NOTE = Ref{Any}($note)))
Core.eval(Quadratics, :(const _TAIL_SECONDS = Ref(0.0)))
Core.eval(Quadratics, :(const _TAIL_LEFT = Ref(0.0)))
# The columns that left, and those of them whose remainder was formed
# (`whereInexact`).
const COLUMNS = zeros(Int, 2)
Core.eval(Quadratics, :(const _TAIL_COLUMNS = $COLUMNS))
define!(how::String)::Nothing =
    (how == "asIs" || Core.eval(Quadratics, Meta.parse(projectedOff(how)));
     nothing)

# Whether the package took a core's terms to cancel (`_cancels`), of every
# call since the list was last emptied: the core is formed and factored in
# the extended precision where it did, and in the working precision where
# it did not. The package's method is kept under another name and called
# by one of its own signature, which notes the answer.
const CANCELS = Bool[]
const CANCELS_HEAD = """
function _cancels(H::Matrix{T}, terms::Union{Nothing, NamedTuple},
                  force::NamedTuple, beside, tolerance::Real;
                  offsets::Real = 0)::Bool where {T}
"""
function watchCancels!()::Nothing
    source = read(SOURCE, String)
    count(CANCELS_HEAD, source) == 1 || error("_cancels is not as it was")
    start = first(findfirst(CANCELS_HEAD, source))
    text = source[start:last(findnext("\nend\n", source, start))]
    Core.eval(Quadratics, Meta.parse(replace(
        text, "function _cancels(" => "function _cancelsAsItIs(")))
    Core.eval(Quadratics, :(const _TAIL_CANCELS = $CANCELS))
    Core.eval(Quadratics, Meta.parse(CANCELS_HEAD * """
    answer = _cancelsAsItIs(H, terms, force, beside, tolerance; offsets)
    push!(_TAIL_CANCELS, answer)
    return answer
end
"""))
    return nothing
end

# =============================================================================
# tails and summary: coreLeaves.jl's, on its programs
# =============================================================================

seedsOr(default::UnitRange{Int})::UnitRange{Int} =
    isempty(SEEDS) ? default :
    (:)(parse.(Int, split(SEEDS, ":"))...)

# Of one program, as coreLeaves.jl's `seed N` has it: how many columns the
# basis keeps, the condition number of their unit columns' Gram matrix, and
# the dependence on the basis, (R + lowR)z: the last column is in the span
# of the others, Uz = 0, and so the coefficients with what their rounding
# lost take z to zero, whatever the basis is made of; how far they do not
# is how far they are from exact (z has whole numbers up to 2).
function detailOf(P::NamedTuple)::NamedTuple
    U = P.U
    basis = Quadratics._madeBasis(U, U' * U, P.C,
                                  zeros(eltype(U), size(U, 2)))
    basis === nothing &&
        return (; rows = P.n, columns = size(U, 2), kept = 0,
                condition = NaN, dependence = NaN)
    kept = U[:, basis.own]
    unit = kept ./ sqrt.(sum(abs2, kept; dims = 1))
    exact = (big.(basis.R) .+ big.(basis.lowR)) * big.(P.z)
    return (; rows = P.n, columns = size(U, 2), kept = length(basis.own),
            condition = cond(unit' * unit),
            dependence = Float64(maximum(abs, exact)))
end

# Which cause a form that is off has. `kept`: the dependence on the basis
# is a half or more, which is z itself (whole numbers): the column that is
# in the span of the others did not leave, and `lowr` has no part in it.
# `dropped`: the cut dropped a lost part of a hundredth of itself or more
# (known with `noted` alone).
# `coefficient`: none was, and yet the dependence on the basis is off zero
# by more than `dependenceOff` (2¹⁴ε², 1e-27 in Float64, where the extended
# precision has it to 1e-29 or better; a core of weight w that leaves wτ
# moves by 1/(τε) times it, three ε at the least τ of these programs): one
# correction left more than what the rounding lost. `working precision`: the dependence is right and the
# core's terms were not taken to cancel, so that the core was formed in the
# working precision, by the rule's own allowance (`_PIVOT_TERMS`).
# `other`: none of these.
dependenceOff(::Type{T}) where {T} = Float64(2.0^14 * eps(T)^2)
function kindOf(row::NamedTuple, limit::Float64)::String
    row.dependence >= 0.5 && return "kept"
    row.largest >= 0.01 && return "dropped"
    row.dependence > limit && return "coefficient"
    return any(row.cancels) ? "other" : "working precision"
end

# coreLeaves.jl's `tails` (in Float64 there), with what was noted of each
# form.
function tailLines(::Type{T}, seeds)::Nothing where {T}
    rows = NamedTuple[]
    limit = dependenceOff(T)
    for seed in seeds
        P = program(seed, T)
        all(isfinite, P.C) || continue
        q, A = quadratic(P, T), stored(P)
        takeNotes!()
        empty!(CANCELS)
        form = Float64(maximum(abs, formed(q) - A) / maximum(abs, A) /
                       eps(T))
        noted, cancels = takeNotes!(), copy(CANCELS)
        x, r = A \ big.(ones(P.n)), solve(q)
        marked = get(r.details, :refinement, nothing) !== nothing
        solution = marked ? 0.0 : Float64(
            maximum(abs, big.(r.x) - x) / maximum(abs, x) / eps(T))
        push!(rows, (; seed, form, solution, marked, cancels, noted...,
                     detailOf(P)...))
    end
    over(v, limits) = join((count(>(t), v) for t in limits), " | ")
    byForm = sort(rows; by = row -> -row.form)
    println(T, ": ", length(rows), " programs; the form off by more than ",
            "30 | 100 | 300 | 1000 ε of A's largest entry: ",
            over([row.form for row in rows], (30, 100, 300, 1000)),
            "; largest ", round(byForm[1].form; sigdigits = 3))
    println("solve(q) where it is not refined, off by more than 30 | 100 | ",
            "300 | 1000 | 1e5 ε: ",
            over([row.solution for row in rows], (30, 100, 300, 1000, 1e5)),
            "; refined: ", count(row -> row.marked, rows))
    println("the worst forms (ε, seed): ",
            [(round(row.form; sigdigits = 3), row.seed)
             for row in first(byForm, 12)])
    off = sort([row for row in rows if row.form > 100];
               by = row -> -row.form)
    if LOWR == "noted"
        dropped = reduce((x, y) -> x .+ y, (row.dropped for row in rows))
        println("lost parts of coefficients on columns that leave: ",
                sum(row -> row.kept_, rows), " kept; dropped by the cut, ",
                "by their size in the cut's units: a tenth or more ",
                dropped[1], ", a hundredth to a tenth ", dropped[2],
                ", a thousandth to a hundredth ", dropped[3], ", less ",
                dropped[4], "; expected of the parts that are no noise, ",
                "from their coefficients' sizes: ",
                round(sum(row -> row.expected, rows); sigdigits = 3),
                " dropped of ", sum(row -> row.inexact, rows))
        real = [row for row in rows if row.largest >= 0.01]
        println("programs with a part dropped at a hundredth of the cut ",
                "or more: ", length(real), "; of the ", length(off),
                " forms off by more than 100 ε, ",
                count(row -> row.largest >= 0.01, off), " are among them")
        if !isempty(real)
            sizes = sort([row.coefficient for row in real])
            halves = sort([row.part / (eps(T(row.coefficient)) / 2)
                           for row in real])
            @printf("the coefficients of those parts: the least %.2e, the median %.2e, the largest %.2e; under 4e-4: %d; the parts, in halves of the last place: the median %.4f, the largest %.4f\n",
                    first(sizes), sizes[cld(end, 2)], last(sizes),
                    count(<(4e-4), sizes), halves[cld(end, 2)], last(halves))
        end
    end
    kinds = kindOf.(off, limit)
    println("the forms off by more than 100 ε, by their cause: ",
            join(("$(count(==(kind), kinds)) $kind"
                  for kind in ("dropped", "coefficient", "working precision",
                               "kept", "other")), ", "),
            LOWR == "noted" ? "" : " (a dropped part is known with " *
                                   "--lowr=noted alone)")
    println("  ε | seed | rows, columns, kept | the condition number of ",
            "the unit columns' Gram matrix | the dependence on the basis, ",
            "(R + lowR)z | the core's terms taken to cancel | the largest ",
            "part dropped, in the cut's units | the part | its coefficient ",
            "| cause")
    for (row, kind) in zip(off, kinds)
        @printf("  %10.3g %6d | %d %d %d | %8.3g | %8.2e | %-3s | %.3f %.3e %.3e | %s\n",
                row.form, row.seed, row.rows, row.columns, row.kept,
                row.condition, row.dependence,
                any(row.cancels) ? "yes" : "no", row.largest, row.part,
                row.coefficient, kind)
    end
    println("the dependence on the basis, (R + lowR)z, by the condition ",
            "number of the unit columns' Gram matrix: programs | of them ",
            "with the column kept (a half or more) | of the others, the ",
            "median | 99 of 100 under | the largest | over ",
            @sprintf("%.1e", limit))
    for (low, high) in ((1, 10), (10, 100), (100, 1000), (1000, Inf))
        all_ = [row.dependence for row in rows
                if low <= row.condition < high]
        isempty(all_) && continue
        d = sort(filter(<(0.5), all_))
        isempty(d) && (d = [NaN])
        @printf("  %5g to %5g | %6d | %5d | %8.2e | %8.2e | %8.2e | %d\n", low,
                high, length(all_), count(>=(0.5), all_), d[cld(end, 2)],
                d[cld(99 * end, 100)], last(d), count(>(limit), d))
    end
    return nothing
end

# =============================================================================
# What the cut protects
# =============================================================================

# A program of generic entries whose last column is exactly in the span of
# the others: a copy of one of them (`kind` :copy), or the sum of the first
# two (:sum), the second being the difference of two columns within a
# factor of two of each other entry by entry, which is exact. Every column
# kept after the first has `outside` of its length outside the span of
# those before it. The core is coreLeaves.jl's, of weight 2⁴⁰ leaving 2¹⁰.
function protectedProgram(seed::Integer, kind::Symbol,
                          outside::Float64)::NamedTuple
    rng = Xoshiro(seed)
    n = rand(rng, 4:6)
    kept = rand(rng, 2:n-1)
    p = kept + 1
    U = zeros(n, p)
    U[:, 1] = randn(rng, n)
    spread = outside / sqrt(1 - outside^2)
    # A column with `outside` of its length outside the columns before it.
    function skew(j::Int)::Vector{Float64}
        before = U[:, 1:j-1]
        along = before * randn(rng, j - 1)
        q = randn(rng, n)
        q .-= before * (before \ q)
        return along ./ norm(along) .+ spread .* q ./ norm(q)
    end
    z = zeros(Int, p)
    first_ = 2
    if kind === :sum
        # total = u₁ ∘ f with f in [1.2, 1.9]: u₂ = total − u₁ is exact, and
        # has about `outside` of its length outside u₁ where the f differ
        # by that much.
        shape = randn(rng, n)
        shape .-= sum(shape .* abs2.(U[:, 1])) / sum(abs2, U[:, 1])
        shape ./= maximum(abs, shape)
        f = 1.55 .+ 0.35 .* min(1.0, 2 * outside) .* shape
        total = U[:, 1] .* f
        U[:, 2] = total .- U[:, 1]
        all(U[:, 1] .+ U[:, 2] .== total) || error("a sum that is not exact")
        U[:, p] = total
        z[1] = z[2] = 1
        first_ = 3
    end
    for j in first_:kept
        U[:, j] = skew(j)
    end
    if kind === :copy
        copied = rand(rng, 1:kept)
        U[:, p] = U[:, copied]
        z[copied] = 1
    end
    z[p] = -1
    c = rand(rng, -3:3, p)
    w, τ = 2.0^40, 2.0^-30
    light = rand(rng, (-1, 1)) * rand(rng, 1:8) / 8
    C = w .* (c * c') .- (w * (1 - τ)) .* ((c .+ z) * (c .+ z)') .+
        light .* Matrix(I, p, p)
    d = (w * τ) * 2.0^(-rand(rng, 0:20)) .* (1 .+ rand(rng, n))
    return (; n, U, C, d, z)
end

function protectedLines(seeds)::Nothing
    println("what the cut protects: the last column a copy, or the exact ",
            "sum of the first two; generic entries; a core of 2^40 that ",
            "leaves 2^10")
    println("kind | outside | programs | the unit columns' condition ",
            "number, median and largest | the form off by more than 1 | 30 ",
            "| 100 | 1000 ε of A's largest entry | 99 of 100 under | ",
            "largest | not folded")
    for kind in (:copy, :sum), outside in (0.13, 0.25, 0.7)
        errors, conditions, unfolded = Float64[], Float64[], 0
        for seed in seeds
            P = protectedProgram(seed, kind, outside)
            q, A = quadratic(P, Float64), stored(P)
            push!(errors, Float64(maximum(abs, formed(q) - A) /
                                  maximum(abs, A) / eps()))
            basis = Quadratics._madeBasis(P.U, P.U' * P.U, P.C,
                                          zeros(size(P.U, 2)))
            if basis === nothing
                unfolded += 1
            else
                columns = P.U[:, basis.own]
                unit = columns ./ sqrt.(sum(abs2, columns; dims = 1))
                push!(conditions, cond(unit' * unit))
            end
        end
        sorted, c = sort(errors), sort(conditions)
        @printf("  %-5s %5.2f %6d | %8.3g %8.3g | %5d %5d %5d %5d | %8.3g %8.3g | %d\n",
                kind, outside, length(errors),
                isempty(c) ? NaN : c[cld(end, 2)], isempty(c) ? NaN : last(c),
                count(>(1), errors), count(>(30), errors),
                count(>(100), errors), count(>(1000), errors),
                sorted[cld(99 * length(sorted), 100)], last(sorted), unfolded)
    end
    return nothing
end

# =============================================================================
# What the remainder costs
# =============================================================================

numbers(name::String, default::Vector{Int})::Vector{Int} =
    (text = option(name, ""); isempty(text) ? default :
     [round(Int, parse(Float64, part)) for part in split(text, ",")])

# n rows and p columns of whole numbers from −3 to 3, the last quarter of
# them each in the span of the others, under a positive core and a
# diagonal of order one: nothing cancels, and p/4 columns leave. A column
# that leaves is the sum or difference of two of the others, or with
# `dense` a combination of all of them by whole numbers from −2 to 2: the
# remainders are formed one kept column after another, of those that some
# column that leaves has a coefficient on.
function costQuadratic(n::Int, p::Int, dense::Bool)::Quadratic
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
    return Quadratic{Float64}(n; b = ones(n), D = Diagonal(1 .+ rand(rng, n)),
                              lowRank = [LowRank(U, zeros(p), B * B' + I)])
end

least(f)::Float64 = minimum(@elapsed(f()) for _ in 1:3)

# The seconds of a warm `solve(q)` at each size, and in one such solve
# those of `remainder`'s own part and of the correction that is there
# today, `_leftOver` (both zero as the package is: neither is clocked).
function costOf(sizes, dense::Bool)::Vector{NTuple{3, Float64}}
    seconds = NTuple{3, Float64}[]
    for (n, p) in sizes
        q = costQuadratic(n, p, dense)
        solve(q)
        whole = least(() -> solve(q))
        Quadratics._TAIL_SECONDS[] = Quadratics._TAIL_LEFT[] = 0.0
        result = solve(q)
        push!(seconds, (whole, Quadratics._TAIL_SECONDS[],
                        Quadratics._TAIL_LEFT[]))
        (n, p) == first(sizes) &&
            println("(", n, " rows, ", p, " columns: ", result.status, ")")
        q = nothing
        GC.gc()
    end
    return seconds
end

function costLines()::Nothing
    sizes = [(n, p) for n in numbers("rows", [10^4, 10^5, 10^6])
             for p in numbers("columns", [4, 24, 96])]
    println("what the remainder costs: ", Threads.nthreads(), " Julia ",
            "threads, ", BLAS.get_num_threads(), " of BLAS, the backend ",
            Quadratics.cpuBackend())
    asItIs = [costOf(sizes, dense) for dense in (false, true)]
    form = LOWR == "asIs" ? "remainder" : LOWR
    define!(form)
    COLUMNS .= 0
    with = [Base.invokelatest(costOf, sizes, dense) for dense in (false, true)]
    form == "remainder" ||
        println("with ", form, ": of ", COLUMNS[1], " columns that left, ",
                COLUMNS[2], " had their remainder formed")
    for (i, name) in enumerate(("sums of two", "dense combinations"))
        println("the columns that leave are ", name, ": rows | columns | ",
                "that leave | solve(q), ms: as it is | with ", form,
                " | of that, its _remainders and their coefficients | the ",
                "correction that is there today (_leftOver) | times as long")
        for ((n, p), (before, _, _), (after, own, left)) in
                zip(sizes, asItIs[i], with[i])
            @printf("  %9d %4d %4d | %10.2f %10.2f %10.2f %10.2f | %5.2f\n",
                    n, p, p ÷ 4, 1e3 * before, 1e3 * after, 1e3 * own,
                    1e3 * left, after / before)
        end
    end
    return nothing
end

# =============================================================================
# The sets
# =============================================================================

short(folder::String)::String =
    strip(read(`git -C $folder rev-parse --short HEAD`, String))
println("# coreTail.jl at ", short(@__DIR__),
        isempty(read(`git -C $(@__DIR__) status --porcelain -- coreTail.jl`,
                     String)) ? "" : " (changed since)",
        ": lowr ", LOWR, "; Quadratics at ", short(pkgdir(Quadratics)),
        "; the backend ", Quadratics.cpuBackend())
"cost" in SETS || (define!(LOWR); watchCancels!())
atexit(() -> startswith(LOWR, "whereInexact") && !("cost" in SETS) &&
             println("# of ", COLUMNS[1], " columns that left, ", COLUMNS[2],
                     " had their remainder formed"))
setprecision(BigFloat, 1024) do
    for set in SETS
        if set == "tails"
            Base.invokelatest(tailLines, TYPE, seedsOr(1:30000))
        elseif set == "seed"
            for seed in seedsOr(1:1)
                Base.invokelatest(oneSeed, seed)
                println("  ", Base.invokelatest(
                    detailOf, program(seed, Float64)))
            end
        elseif set == "summary"
            Base.invokelatest(summary, Float64, seedsOr(1:3000))
            Base.invokelatest(summary, Float32, seedsOr(1:3000))
        elseif set == "protected"
            Base.invokelatest(protectedLines, seedsOr(1:2000))
        elseif set == "cost"
            costLines()
        elseif set == "theirs"
            Base.invokelatest(tails, seedsOr(1:30000))
        else
            error("unknown set: $set")
        end
        flush(stdout)
    end
end
