# The examples of the manual (docs/manual.md and its chapters, docs/manual/)
# run as written: every ```julia block, in order through the chapters, in one
# fresh module, without an error. Their values are checked by hand when the
# manual is written; this keeps them running as the code changes. The math of
# the manual and the developer notes is checked too, as GitHub typesets it
# (docs/checkMath.jl).

docsChecker = Module(:MathCheck)
Base.include(docsChecker, joinpath(@__DIR__, "..", "docs", "checkMath.jl"))

@testset "the manual's examples run" begin
    docs = joinpath(@__DIR__, "..", "docs")
    pages = docsChecker.CheckMath.pages(joinpath(docs, "manual.md"))
    blocks = [(relpath(page, docs), m.captures[1]) for page in pages
              for m in eachmatch(r"```julia\n(.*?)```"s, read(page, String))]
    @test !isempty(blocks)
    sandbox = Module(:ManualExamples)
    for (k, (page, block)) in enumerate(blocks)
        ran = try
            Base.include_string(sandbox, block, "docs/$page, block $k")
            true
        catch err
            @error "docs/$page, block $k" exception = (err, catch_backtrace())
            false
        end
        @test ran
    end
end

@testset "the docs' math as GitHub typesets it" begin
    # docs/checkMath.jl: no formula that GitHub would alter or leave untypeset,
    # and no page of the manual over GitHub's budget of math (the notes are
    # one page over it until they are split).
    checker = docsChecker.CheckMath
    docs = joinpath(@__DIR__, "..", "docs")
    for document in ("manual.md", "developer-notes.md"),
        page in checker.pages(joinpath(docs, document))

        file = relpath(page, docs)
        text = read(page, String)
        found = checker.findings(text)
        for f in found
            @error "docs/$file:$(f.line): $(f.reason)" f.span
        end
        @test isempty(found)
        document == "manual.md" || continue
        cost = checker.cost(text)
        cost <= checker.pageBudget ||
            @error "docs/$file: split the page, its math is over budget" cost
        @test cost <= checker.pageBudget
    end
end

@testset "every public name has a docstring" begin
    # (Julia 1.10 has no `public`, so the list is unavailable there.)
    if VERSION >= v"1.11"
        for name in names(Quadratics; all = true)
            (name === :Quadratics || !Base.ispublic(Quadratics, name)) &&
                continue
            documented = Base.Docs.hasdoc(Quadratics, name)
            documented || @error "no docstring for Quadratics.$name"
            @test documented
        end
    end
end
