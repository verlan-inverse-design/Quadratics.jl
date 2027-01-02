# Check the values that the manual's comments quote (CLAUDE.md, Tests): run
# every ```julia block of the manual's pages in order (docs/manual.md, the
# front page, and its chapters in docs/manual/), in one module, as
# test/test_manual.jl does, and print the value of every expression whose
# line ends in a comment beside that comment, for comparison by eye. Run it
# in an environment with Quadratics and JLArrays, for example the benchmark
# environment:
#
#     julia --project=<environment> docs/checkManual.jl docs/manual.md
include(joinpath(@__DIR__, "checkMath.jl"))
blocks = [(page, m.captures[1]) for page in CheckMath.pages(ARGS[1])
          for m in eachmatch(r"```julia\n(.*?)```"s, read(page, String))]
sandbox = Module(:ManualCheck)
failures = 0
for (k, (page, block)) in enumerate(blocks)
    println("─"^78, "\n$page, block $k")
    position = 1
    while position <= lastindex(block)
        start = position
        expression, position = Meta.parse(block, position; greedy = true)
        expression === nothing && break
        lines = split(rstrip(block[start:prevind(block, position)]), '\n')
        comment = match(r"#\s*(.*)$", last(lines))
        value = try
            Core.eval(sandbox, expression)
        catch err
            global failures += 1
            println("  ERROR in: ", strip(first(lines)), "\n    ",
                    sprint(showerror, err))
            continue
        end
        if comment !== nothing && !startswith(strip(last(lines)), "#")
            # The package loads inside this loop, so its `show` methods are
            # newer than the loop's world: call them in the latest one.
            shown = Base.invokelatest(sprint, show, value;
                                      context = :limit => true)
            length(shown) > 100 && (shown = first(shown, 100) * "…")
            code = strip(replace(last(lines), r"#.*$" => ""))
            println("  ", first(code, 50), "\n      → ", shown,
                    "\n      # ", comment.captures[1])
        end
    end
end
println("\n$failures failures")
exit(failures == 0 ? 0 : 1)
