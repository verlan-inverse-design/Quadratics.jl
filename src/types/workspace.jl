# The workspace (src/workspace.jl).

# Storage that the solvers reuse across calls instead of allocating arrays of
# size n, kept by role, element type, size and device. Constructor and
# documentation: src/workspace.jl.
struct Workspace
    arrays::Dict{Any, Any}
end
