# The tables of the records that lines.jl (and the scripts like it) write:
# for each line (n, F) and each column of errors, the median, the 90th and
# 99th of 100 and the worst, over the programs with the given seeds. From
# the repository's root (no package needed):
#
#     julia experimental/columnFactor/summary.jl [SEEDS32 SEEDS128] FILE...
#
# where SEEDS32 and SEEDS128 (optional, e.g. 100 40: the notes' seeds) keep
# the programs of seeds 1 to that many on lines of 32 and of 128 rows.
using Printf

function readRecords(files::Vector{String})::Vector{Dict{String, String}}
    records = Dict{String, String}[]
    for file in files
        lines = readlines(file)
        isempty(lines) && continue
        header = split(lines[1], '\t')
        for line in lines[2:end]
            fields = split(line, '\t'; keepempty = true)
            length(fields) == length(header) || continue
            fields[1] == "n" && continue
            push!(records, Dict(String(h) => String(f)
                                for (h, f) in zip(header, fields)))
        end
    end
    return records
end

value(r::Dict, k::String)::Float64 =
    (s = get(r, k, "NaN"); s in ("true", "false") ? Float64(s == "true") :
                           something(tryparse(Float64, s), NaN))

# The p-th of 100 of the finite values of v (NaN where none is); a value
# that is not finite (a method that failed) counts as the largest.
function at(v::Vector{Float64}, p::Real)::Float64
    w = filter(!isnan, v)
    isempty(w) && return NaN
    s = sort(w)
    return s[clamp(ceil(Int, p * length(s)), 1, length(s))]
end
shown(x::Float64)::String = isnan(x) ? "-" : isinf(x) ? "Inf" :
    x < 100 ? @sprintf("%.2g", x) : x < 1e4 ? @sprintf("%.0f", x) :
    @sprintf("%.1e", x)
quartet(v)::String = join(shown.([at(v, .5), at(v, .9), at(v, .99),
                                  at(v, 1.0)]), " ")

const COLUMNS = ["solve", "raw", "second", "forms", "fast", "exactForm",
                 "noLow", "solvedForm", "roundedW", "form64", "σAll", "σU",
                 "house", "houseX",
                 "chol2", "chol1", "rounded", "chol2Rounded", "refFormed",
                 "refProducts", "chol2Refined", "refProductsIt",
                 "chol2RefinedIt",
                 "basisOrder", "stored", "κ", "condition"]

# The columns that name a program and are not measured.
const IDENTIFIERS = ["n", "F", "seed", "file", "grouping", "w", "step",
                     "case", "notes", "seconds", "tSolve", "folded"]

function summarize(records, keep)::Nothing
    for r in records
        haskey(r, "F") || (r["F"] = "0")
    end
    lines = sort(unique([(Int(value(r, "n")), Int(value(r, "F")))
                         for r in records]))
    println("median, 90th and 99th of 100, worst (errors of x in ε‖x‖; ",
            "σ: the program's sensitivity; κ: the reduced columns' ",
            "condition number at unit norms; condition: the notes' ",
            "factors' Gram matrix)")
    for (n, F) in lines
        here = [r for r in records if Int(value(r, "n")) == n &&
                                      Int(value(r, "F")) == F &&
                                      (!haskey(r, "seed") ||
                                       value(r, "seed") <= keep(n))]
        isempty(here) && continue
        col(k) = [value(r, k) for r in here]
        if haskey(here[1], "m")
            m, rem = col("m"), col("remainders")
            @printf("\n%d rows, %d families: %d programs, ", n, F,
                    length(here))
            @printf("reduced columns %d to %d (median %d), ", minimum(m),
                    maximum(m), at(m, .5))
            @printf("remainders median %d, more columns than rows in %d, ",
                    at(rem, .5), count(>(n), m))
            @printf("refined by solve(q) %d\n",
                    Int(sum(filter(!isnan, col("refined")))))
        else
            @printf("\n%d rows, %d families: %d programs\n", n, F,
                    length(here))
        end
        known = [k for k in COLUMNS if haskey(here[1], k)]
        others = [k for k in keys(here[1]) if !(k in COLUMNS) &&
                  !(k in IDENTIFIERS) &&
                  any(r -> !isnan(value(r, k)), here)]
        for k in [known; sort(others)]
            @printf("  %-14s %s\n", k, quartet(col(k)))
        end
        # The counts: exact, the package's certified one (-1: not
        # certified), and I + S's in two words.
        if haskey(here[1], "negatives") && haskey(here[1], "smallCount")
            exact_, package, small = col("negatives"), col("packageCount"),
                                     col("smallCount")
            known = .!isnan.(exact_) .& (exact_ .>= 0)
            @printf("  counts: %d programs with an exact count ",
                    count(known))
            @printf("(negative in %d); the package right %d, ",
                    count(known .& (exact_ .> 0)),
                    count(known .& (package .== exact_)))
            @printf("not certified %d, wrong %d; ",
                    count(known .& (package .== -1)),
                    count(known .& (package .!= -1) .& (package .!= exact_)))
            @printf("I + S right %d, wrong %d, ",
                    count(known .& (small .== exact_)),
                    count(known .& (small .>= 0) .& (small .!= exact_)))
            @printf("with values left unresolved %d\n",
                    count(known .& (col("smallUnresolved") .> 0)))
        end
        # Each error against the program's own sensitivity.
        σ = col("σAll")
        for k in ("solve", "raw", "second", "house", "chol2", "chol2Refined")
            haskey(here[1], k) || continue
            ratio = col(k) ./ σ
            @printf("  %-12s over σ: %s; beyond 10σ in %d, ", k,
                    quartet(ratio), count(>(10), filter(!isnan, ratio)))
            @printf("beyond 100 ε in %d\n",
                    count(>(100), filter(!isnan, col(k))))
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    numbers = [tryparse(Int, a) for a in ARGS]
    if length(ARGS) >= 2 && numbers[1] !== nothing && numbers[2] !== nothing
        s32, s128 = numbers[1], numbers[2]
        files = ARGS[3:end]
    else
        s32, s128 = typemax(Int), typemax(Int)
        files = ARGS
    end
    summarize(readRecords(String.(files)), n -> n <= 32 ? s32 : s128)
end
