# The examples of the manual (docs/manual.md) run as written: every ```julia
# block, in order, in one fresh module, without an error. Their values are
# checked by hand when the manual is written; this keeps them running as the
# code changes. The math of the manual and the developer notes is checked too,
# as GitHub typesets it (docs/checkMath.jl).

@testset "the manual's examples run" begin
    manual = read(joinpath(@__DIR__, "..", "docs", "manual.md"), String)
    blocks = [m.captures[1] for m in eachmatch(r"```julia\n(.*?)```"s, manual)]
    @test !isempty(blocks)
    sandbox = Module(:ManualExamples)
    for (k, block) in enumerate(blocks)
        ran = try
            Base.include_string(sandbox, block, "docs/manual.md, block $k")
            true
        catch err
            @error "docs/manual.md, block $k" exception = (err,
                                                           catch_backtrace())
            false
        end
        @test ran
    end
end

@testset "the docs' math as GitHub typesets it" begin
    # docs/checkMath.jl: no formula that GitHub would alter or leave untypeset.
    checker = Module(:MathCheck)
    Base.include(checker, joinpath(@__DIR__, "..", "docs", "checkMath.jl"))
    docs = joinpath(@__DIR__, "..", "docs")
    for document in ("manual.md", "developer-notes.md"),
        page in checker.CheckMath.pages(joinpath(docs, document))

        file = relpath(page, docs)
        found = checker.CheckMath.findings(read(page, String))
        for f in found
            @error "docs/$file:$(f.line): $(f.reason)" f.span
        end
        @test isempty(found)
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
