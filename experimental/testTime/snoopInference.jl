# A test file of Quadratics under SnoopCompile's `@snoop_inference`: the
# seconds of type inference and of code generation that every compiled code
# instance carries (SnoopCompileCore 3.1 on Julia 1.12 and later), summed,
# by the module that owns the method and by method, beside the compiler's
# own count. From the checkout's root, in an environment that has
# SnoopCompile besides the tests' packages, the packages loaded once before
# so that nothing is precompiled in the run:
#
#     julia --startup-file=no --project=ENV --threads=4 \
#         experimental/testTime/snoopInference.jl [test_columnBasis.jl]
#
# A method's seconds are those of its own instances, not of what they call.
using SnoopCompileCore
const FILE = isempty(ARGS) ? "test_columnBasis.jl" : ARGS[1]
empty!(ARGS)
push!(ARGS, FILE)
const RUN = @timed (@snoop_inference include(joinpath(pwd(), "test",
                                                      "runtests.jl")))
println("# time ", RUN.time, " s, compile_time ", RUN.compile_time,
        " s, recompile_time ", RUN.recompile_time, " s, gctime ", RUN.gctime,
        " s")
flush(stdout)
using SnoopCompile

inferred(node)::Float64 = exclusive(node; include_llvm = false)
generated(node)::Float64 = exclusive(node; include_llvm = true) -
                           inferred(node)
methodOf(node) = try
    Core.MethodInstance(node).def
catch
    :unknown
end
moduleOf(m)::String = m isa Method ? string(Base.moduleroot(m.module)) :
                      string(m)
shown(x::Real, digits::Int)::String = lpad(round(x; digits), 8)

function report(run)::Nothing
    flat = flatten(run)
    println("# frames: ", length(flat), "; inference, exclusive seconds ",
            "summed: ", round(sum(inferred, flat); digits = 1),
            "; code generation: ", round(sum(generated, flat); digits = 1),
            "; entries into inference: ", length(run.children))
    byMethod = Dict{Any, Vector{Float64}}()
    for node in flat
        get!(byMethod, methodOf(node), [0.0, 0.0, 0.0]) .+=
            (inferred(node), generated(node), 1.0)
    end
    byModule = Dict{String, Vector{Float64}}()
    for (m, sums) in byMethod
        get!(byModule, moduleOf(m), [0.0, 0.0, 0.0]) .+= sums
    end
    println("\nby the module that owns the method: inference s, code ",
            "generation s, frames")
    ranked = sort(collect(byModule); by = kv -> -sum(kv[2][1:2]))
    for (name, sums) in first(ranked, 14)
        println("  ", shown(sums[1], 1), " ", shown(sums[2], 1), " ",
                lpad(Int(sums[3]), 8), "  ", name)
    end
    for (title, index) in (("inference", 1), ("code generation", 2))
        println("\nby method, exclusive seconds of ", title, " (the 70 ",
                "largest; then the other's seconds, the frames):")
        ranked = sort(collect(byMethod); by = kv -> -kv[2][index])
        for (m, sums) in first(ranked, 70)
            println("  ", shown(sums[index], 2), " s  ",
                    shown(sums[3 - index], 2), " s ", lpad(Int(sums[3]), 6),
                    "  ", first(replace(string(m), pwd() => "."), 200))
        end
    end
    return nothing
end

report(RUN.value)
