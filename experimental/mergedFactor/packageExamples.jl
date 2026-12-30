# The package's own test helpers and examples, in a module of their own:
# its rule quadratics of every shape that the direct methods distinguish
# (`ruleQuadratic`, `RULE_SHAPES`), a rule of the minimal interface
# (`ProductsOnlyRule`), the mixed quadratic of the reference's data
# (`mixedQuadratic`), the dense references in BigFloat of a quadratic as
# stored, rule parts and equalities included (`heldReference`, `onS`), and
# the photonic shape on mixed fields (`photonicData`). Nothing is copied:
# the helpers are loaded as the package's runner loads them (what
# test/runtests.jl does before it includes test/helpers.jl, then that
# file), and the photonic shape is read from the test file that defines it.
# The environment needs the helpers' packages (Adapt, GenericLinearAlgebra,
# JLArrays) beside Quadratics.
module PackageExamples

const TESTS = joinpath(@__DIR__, "..", "..", "test")
let runner = joinpath(TESTS, "runtests.jl"), source = read(runner, String)
    before = first(findfirst("include(\"helpers.jl\")", source)) - 1
    Base.include_string(@__MODULE__, source[1:before], runner)
end
include(joinpath(TESTS, "helpers.jl"))
for ex in Meta.parseall(read(joinpath(TESTS, "test_mixedRules.jl"),
                             String)).args
    ex isa Expr && ex.head === :function && ex.args[1] isa Expr &&
        ex.args[1].head === :call && ex.args[1].args[1] === :photonicData &&
        Core.eval(@__MODULE__, ex)
end

end # module
