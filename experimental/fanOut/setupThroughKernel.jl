# What the fast form's setup costs with its products in twice the precision
# taken by the package's kernel (the README beside this file: question 6,
# and *Found on the way*).
#
# `formsSetup` (experimental/familyForms/fastForms.jl) takes what a column
# leaves outside the columns kept before it as u − R a, R in the working
# precision and a in twice it (`FamilyForms._covered`, `FastForms._few!`).
# Its `R * a` is LinearAlgebra's generic product, Double64 term by term, and
# not the package's `_addTwiceTimes!`: what is made faster in that kernel
# does not reach the setup. This script times the setup as it is; then it
# defines those two functions again, in this process only and with nothing
# else changed, so that the product is `Quadratics._addTimes!`'s (the kernel
# for Float64 and Double64), and times it again. A line has the seconds of
# both, where a profile's samples fall, the columns on the basis, and how
# far `solveFast`'s x on either setup is from the package's `solve`.
#
# From the repository's root, one process alone on the machine:
#
#     julia --project=ENV --threads=4 \
#         experimental/fanOut/setupThroughKernel.jl [--quick] [--long]
#
# `--quick` runs small sizes, to check the script; `--long` adds the chain
# of 128 blocks. And the prototype's own testsets with the two functions
# defined again before them, a file a process:
#
#     julia --project=ENV experimental/fanOut/setupThroughKernel.jl \
#         tests|testsForms [asIs]
#
# (`tests`: familyForms/testsFast.jl; `testsForms`: familyForms/tests.jl;
# `asIs`: without the two functions defined again, for what fails anyway.
# Every testset is run, and the process ends with 1 if one did not pass.)
using LinearAlgebra, Printf, Profile, Random, Test
import Quadratics as Quad

const FORMS = joinpath(@__DIR__, "..", "familyForms")
const QUICK = "--quick" in ARGS
const LONG = "--long" in ARGS
# The file of the prototype whose testsets are asked for, if any.
const TESTS = "tests" in ARGS ? joinpath(FORMS, "testsFast.jl") :
              "testsForms" in ARGS ? joinpath(FORMS, "tests.jl") : nothing
const AS_IS = "asIs" in ARGS

# R a in the element type of a, wider than R's, by the package's product for
# that pair of types: `_addTwiceTimes!` for Float64 and Double64.
function twiceTimes(R::Matrix, a::Vector{TE})::Vector{TE} where {TE}
    Y = zeros(TE, size(R, 1), 1)
    Quad._addTimes!(Y, R, reshape(a, :, 1))
    return vec(Y)
end

# The two functions as familyForms.jl and fastForms.jl have them (at
# 774b9b5 and at 52754e0 alike), but for `R * a`, which is `twiceTimes`.
const COVERED = quote
    function _covered((; R, Q, S)::NamedTuple, u::Vector{TE})::Tuple where {TE}
        a, left = zeros(TE, size(R, 2)), u
        isempty(a) && return a, left
        for _ in 1:8
            more = UpperTriangular(S) \ (Q' * eltype(Q).(left))
            a = a .+ more
            left = u .- Main.twiceTimes(R, a)
            norm(more) <= eps(real(TE)) * norm(a) && break
        end
        return a, left
    end
end
const FEW = quote
    function _few!(a::Vector{TE}, left::Vector{TE}, v::Vector{TE}, R::Matrix,
                   zeroTo::Real)::Tuple where {TE}
        allowed, dropped = max(2 * norm(left), zeroTo), zero(real(TE))
        for k in sortperm(abs.(a))
            iszero(a[k]) && continue
            dropped + abs(a[k]) > allowed && break
            dropped += abs(a[k])
            a[k] = 0
        end
        return a, iszero(dropped) ? left : v .- Main.twiceTimes(R, a)
    end
end

# The testsets of a file of the prototype: its lines to its last `include`
# first, which define the modules; the two functions again; and the rest,
# one statement after another, so that a testset that does not pass does
# not end the run. (A statement each here too, at the top level: each sees
# what the one before it defined.)
function testLines(file::String, head::Bool)::String
    lines = readlines(file)
    last_ = findlast(startswith("include("), lines)
    return join(head ? lines[1:last_] : [fill("", last_); lines[last_+1:end]],
                "\n")
end
function announce(file::String)::Nothing
    println("# the testsets of experimental/familyForms/", basename(file),
            AS_IS ? " as they are" : " with `_covered`" *
            (isdefined(Main, :FastForms) ? " and `_few!`" : "") *
            " taking R a by the package's product", "; Quadratics at ",
            strip(read(`git -C $(pkgdir(Quad)) rev-parse --short HEAD`,
                       String)))
    return nothing
end
function testsets(code::String, file::String)::Int
    failed = 0
    for statement in Meta.parseall(code; filename = file).args
        statement isa LineNumberNode && continue
        try
            Core.eval(Main, statement)
        catch err
            err isa Test.TestSetException || rethrow()
            failed += 1
        end
    end
    println("# testsets that did not pass: ", failed)
    return failed
end
TESTS === nothing || include_string(Main, testLines(TESTS, true), TESTS)
TESTS === nothing || AS_IS || Core.eval(Main.FamilyForms, COVERED)
TESTS === nothing || AS_IS || isdefined(Main, :FastForms) &&
    Core.eval(Main.FastForms, FEW)
TESTS === nothing || announce(TESTS)
TESTS === nothing || exit(min(testsets(testLines(TESTS, false), TESTS), 1))

include(joinpath(FORMS, "measureFast.jl"))
# The tests' and the harnesses' thread count (the plan's W8), for
# LinearAlgebra's own products and factorizations; faer's are sequential.
BLAS.set_num_threads(4)

# The playground's sheet where its checkout is beside this file's, and a
# short one otherwise.
const SHEET = joinpath(@__DIR__, "..", "..", "..", "subSetSum-playground",
                       "experiments", "machineSheet.jl")
isfile(SHEET) && include(SHEET)
function sheet()::Nothing
    if isfile(SHEET)
        machineSheet()
    else
        println("# ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS,
                " logical processors; Julia ", VERSION)
    end
    git(arguments...) = strip(read(`git -C $(pkgdir(Quad)) $arguments`,
                                   String))
    println("# Quadratics at ", git("rev-parse", "--short", "HEAD"),
            " (its src/ as of ", git("log", "-1", "--format=%h", "--", "src"),
            "), its CPU backend ", Quad.cpuBackend(),
            "; ", BLAS.get_num_threads(), " BLAS threads, ",
            Threads.nthreads(), " Julia threads")
    return nothing
end

# One block of `rows` rows with `columns` columns, in families of three as
# `timed` makes them, a quarter of them in the directions of the first
# (measureFanOut.jl's).
function oneBlock(rows::Int, columns::Int)::Quadratic
    rng = Xoshiro(1)
    families = max(columns ÷ 3, 2)
    made = [heavy(rng, randn(rng, rows, 3), 1e8, [1])
            for _ in 1:families - families ÷ 4]
    for k in 1:families ÷ 4
        push!(made, heavy(rng, made[k][1] * randn(rng, 3, 3), 1e8, [1]))
    end
    return quadratic(rng, [rows], made)
end

# The instances of measureFanOut.jl's set `setup`, by name.
function instances()::Vector{Pair{String, Function}}
    made = Pair{String, Function}[]
    for rows in (QUICK ? (10^4,) : (10^4, 10^5, 10^6))
        push!(made, "one block, 24 columns" => () -> timed(1, rows, 6))
    end
    for columns in (QUICK ? (48,) : (48, 96, 192, 384))
        push!(made, "one block of 2·10⁴ rows" =>
                    () -> oneBlock(2 * 10^4, columns))
    end
    for blocks in (QUICK ? (8,) : LONG ? (8, 16, 32, 64, 128) :
                   (8, 16, 32, 64))
        push!(made, "a chain of blocks of 200" => () -> inChain(blocks, 200))
    end
    for blocks in (QUICK ? (8,) : (8, 128, 512))
        push!(made, "pairs of blocks of 200" =>
                    () -> inPairs(blocks, 200, 4))
    end
    return made
end

# Where a profile's samples of a setup fall, in percent: on the product R a
# in twice the precision itself (LinearAlgebra's generic one, or the
# package's kernel, on whichever thread); on the rest of what a column
# leaves outside those before it (`_covered`, `_few!`); on a column joining
# the basis (`_joined`); and on the rest.
function shares(q::Quadratic)::NTuple{4, Float64}
    Profile.clear()
    Profile.init(; n = 10^7, delay = 0.002)
    Profile.@profile formsSetup(q)
    data, lineInfo = Profile.retrieve()
    counts = Dict(:product => 0, :twice => 0, :joined => 0, :rest => 0)
    first_ = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        frames = reduce(vcat, [lineInfo[ip]
                               for ip in data[first_:i - Profile.nmeta - 2]];
                        init = Base.StackTraces.StackFrame[])
        asleep = data[i - Profile.META_OFFSET_SLEEPSTATE] == 2
        first_ = i + 1
        asleep && continue
        on(names...) = any(frame -> frame.func in names, frames)
        kernel = on(:_addTwiceTimes!, :_addTwiceRows!)
        on(:formsSetup) || kernel || continue
        covered = on(:_covered, :_few!)
        class = kernel || covered && on(:generic_matvecmul!,
                                        :_generic_matvecmul!) ? :product :
                covered ? :twice : on(:_joined) ? :joined : :rest
        counts[class] += 1
    end
    all_ = max(sum(values(counts)), 1)
    return Tuple(100 * counts[class] / all_
                 for class in (:product, :twice, :joined, :rest))
end

# One setup of an instance: its seconds (the least of a few where it is
# short), the shares, the columns on its basis, the groups' columns on it,
# `solveFast`'s x on it and how that ended.
function measured(make::Function)::NamedTuple
    q = make()
    seconds_ = @elapsed (setup = formsSetup(q))
    for _ in 1:(seconds_ < 0.5 ? 4 : 0)
        seconds_ = min(seconds_, @elapsed formsSetup(q))
    end
    now = fast(setup, q)
    return (; seconds = seconds_, shares = shares(q), n = q.n,
            columns = sum(group -> size(group.U, 2), q.lowRank),
            covered = sum(part -> part.m, setup.parts), N = setup.N,
            x = now.x, status = now.status, package = solve(q).x)
end

apart(a, b)::Float64 = Float64(norm(a .- b) / norm(b))

function line(name::String, asIs::NamedTuple, kernel::NamedTuple)::Nothing
    @printf("  %-25s %8d rows %5d columns (%5d and %5d on the basis) | as it is %8.3f s: the product %3.0f%%, the rest of a covered column %3.0f%%, a column joining %3.0f%%, the rest %3.0f%% | by the kernel %8.3f s (%4.1f times faster): %3.0f%%, %3.0f%%, %3.0f%%, %3.0f%% | x apart from solve's %7.1e and %7.1e (%s, %s), from each other %7.1e; the columns on the bases apart %7.1e\n",
            name, asIs.n, asIs.columns, asIs.covered, kernel.covered,
            asIs.seconds, asIs.shares..., kernel.seconds,
            asIs.seconds / kernel.seconds, kernel.shares...,
            apart(asIs.x, asIs.package), apart(kernel.x, kernel.package),
            asIs.status, kernel.status, apart(kernel.x, asIs.x),
            size.(kernel.N) == size.(asIs.N) ?
            maximum(apart.(kernel.N, asIs.N)) : NaN)
    flush(stdout)
    return nothing
end

# Compiled first, on a small instance: the setup, `solveFast` and `solve`.
warm()::Nothing = (measured(() -> timed(1, 1000, 6)); nothing)

sheet()
println("\n## the fast form's setup as it is, and with R a in twice the ",
        "precision by the package's kernel (the shares are of a profile's ",
        "samples, on all threads)")
warm()
const BEFORE = [name => measured(make) for (name, make) in instances()]
Core.eval(FamilyForms, COVERED)
Core.eval(FastForms, FEW)
warm()
for ((name, asIs), (_, make)) in zip(BEFORE, instances())
    line(name, asIs, measured(make))
end
