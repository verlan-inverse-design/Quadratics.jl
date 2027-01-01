# What the measurements and the tests share: the prototype, the package's
# test helpers (the instances and the dense references, loaded as they are)
# and `mergedProgram` of test_mergedSolve.jl.
using LinearAlgebra, Printf, Random, Test
# (Once, for several scripts in one process.)
if !isdefined(Main, :mergedProgram)
    tests = joinpath(dirname(dirname(@__DIR__)), "test")
    # The lines of a file of the tests before the first that starts so.
    before(file, start) = include_string(Main, join(Iterators.takewhile(
        !startswith(start), eachline(joinpath(tests, file))), "\n"))
    before("runtests.jl", "include(\"helpers.jl\")")
    include(joinpath(tests, "helpers.jl"))
    # (The programs stand before the first testset of their file.)
    before("test_mergedSolve.jl", "@testset")
end
# A function of a test file by its name, where the file has testsets before
# it: the lines from its signature to the end that closes it.
function borrow(file::String, name::String)::Nothing
    lines = readlines(joinpath(dirname(dirname(@__DIR__)), "test", file))
    first = findfirst(startswith("function $name("), lines)
    last = findnext(==("end"), lines, first)
    include_string(Main, join(lines[first:last], "\n"))
    return nothing
end
include(joinpath(@__DIR__, "complementProducts.jl"))
using .ComplementProducts: ComplementProducts, complementCheck,
                           complementSetup, complementSolve, innerMethod

# Where the tables go, and a line of one, to the file and the screen.
const OUTPUT = get(ENV, "W32_OUTPUT", mktempdir())
function say(io::IO, line::AbstractString)::Nothing
    println(io, line)
    println(line)
    flush(io)
    flush(stdout)
    return nothing
end

# The least, the median and the most of a list, and "-" for none.
three(v::AbstractVector)::String =
    isempty(v) ? "-" : @sprintf("%.2g / %.2g / %.2g", minimum(v),
                                sort(v)[cld(end, 2)], maximum(v))
