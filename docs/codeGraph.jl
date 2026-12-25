# The call graph of Quadratics and of subSetSum-playground, the program that
# calls it, as tables: every function definition (method), struct, constant
# and public name of the two `src` trees, the names each method calls (of the
# trees, and of a watch list of LinearAlgebra's names and operators), its loop
# nesting, and a normalized token stream for comparing methods. Tests,
# experiments and documents are scanned for the names they use, so that a
# function's users are known by kind. `docs/plans/computationalTree.md` and
# `docs/plans/restructure.md` were drawn from these tables.
#
#     julia docs/codeGraph.jl OUT [path to subSetSum-playground]
#
# writes into OUT: methods.tsv (file, lines, signature, calls), edges.tsv (from
# a method to a name), external.tsv (calls of other modules, the watch list's
# among them), types.tsv, consts.tsv, public.tsv, includes.tsv, outside.tsv
# (uses outside `src`) and tokens.tsv. Without the second argument the
# playground is looked for beside this repository, and left out if absent.
#
# The resolution is at the level of names: Julia dispatches on types that a
# parser does not see, so an edge runs from a method to a *name*, and a
# name's methods are taken together. Functions passed as values, and structs
# called as functions, are not seen.

const JS = Base.JuliaSyntax

const QUADRATICS = dirname(@__DIR__)
const PLAYGROUND = length(ARGS) >= 2 ? ARGS[2] :
                   joinpath(dirname(QUADRATICS), "subSetSum-playground")

const REPOS = filter(repo -> isdir(repo.root), [
    (key = "Q", name = "Quadratics", root = QUADRATICS),
    (key = "P", name = "SubsetSumPlayground", root = PLAYGROUND),
])

# Names of LinearAlgebra (and Base's dense algebra) whose use outside the
# backends is of interest.
const WATCH = Set([
    "mul!", "dot", "norm", "qr", "qr!", "eigen", "eigen!", "eigvals",
    "eigvals!", "eigvecs", "eigmin", "eigmax", "svd", "svd!", "svdvals",
    "cholesky", "cholesky!", "lu", "lu!", "ldiv!", "rdiv!", "lmul!", "rmul!",
    "axpy!", "axpby!", "BLAS", "LAPACK", "Hermitian", "Symmetric",
    "UpperTriangular", "LowerTriangular", "UnitLowerTriangular",
    "UnitUpperTriangular", "opnorm", "tr", "det", "logdet", "inv", "pinv",
    "kron", "diag", "diagm", "Diagonal", "normalize!", "normalize", "rank",
    "nullspace", "cond", "triu", "tril", "triu!", "tril!", "isposdef",
    "bunchkaufman", "bunchkaufman!", "schur", "hessenberg", "givens",
    "copytri!", "ishermitian", "issymmetric", "SymTridiagonal",
    "Tridiagonal", "Bidiagonal", "I", "UniformScaling", "QRPivoted",
    "ColumnNorm", "NoPivot", "RowMaximum", "adjoint", "transpose",
    "checksquare", "rotate!", "reflect!", "lq", "factorize", "sylvester",
    "exp", "sqrt",
])

kindstr(n)::String = string(JS.kind(n))
isleaf(n)::Bool = JS.is_leaf(n)
kids(n)::Any = isleaf(n) ? () : JS.children(n)
text(n)::String = String(JS.sourcetext(n))
line(n)::Int = JS.source_line(n)

function lastLine(n)::Int
    src = n.source
    lb = JS.last_byte(n)
    return JS.source_line(src, lb)
end

"The name a definition's signature gives: (name, qualifier, callable)."
function signatureName(sig)::Union{Nothing, Tuple{String, String}}
    n = sig
    while kindstr(n) in ("where", "::") && !isleaf(n) && length(kids(n)) >= 1
        k = kindstr(n)
        first = kids(n)[1]
        # `::` with one child is `(::T)(...)`'s head, handled by the caller.
        if k == "::" && !(kindstr(first) in ("call", "where", "::"))
            break
        end
        n = first
    end
    k = kindstr(n)
    if k == "Identifier"
        return (text(n), "")
    elseif k == "call" || k == "dotcall"
        callee = kids(n)[1]
        return calleeName(callee)
    elseif k == "."
        cs = kids(n)
        return (text(cs[end]), text(cs[1]))
    elseif k == "curly"
        return calleeName(kids(n)[1])
    end
    return nothing
end

function calleeName(c)::Union{Nothing, Tuple{String, String}}
    k = kindstr(c)
    if k == "Identifier"
        return (text(c), "")
    elseif k == "."
        cs = kids(c)
        length(cs) == 2 || return nothing
        last = cs[2]
        lk = kindstr(last)
        nm = lk == "quote" && !isleaf(last) ? text(kids(last)[1]) : text(last)
        return (nm, text(cs[1]))
    elseif k == "curly"
        return calleeName(kids(c)[1])
    elseif k == "::"
        cs = kids(c)
        return ("(::" * text(cs[end]) * ")", "")
    elseif k == "parens" && length(kids(c)) == 1
        return calleeName(kids(c)[1])
    elseif k == "macro_name" || k == "macrocall"
        return nothing
    end
    return nothing
end

mutable struct Method
    id::Int
    repo::String
    file::String
    name::String
    qualifier::String
    line::Int
    lastLine::Int
    signature::String
    hasDoc::Bool
    inStruct::String
    calls::Dict{String, Vector{Int}}        # unqualified callee => lines
    qualified::Dict{String, Vector{Int}}    # "Mod.name" => lines
    refs::Dict{String, Vector{Int}}         # identifiers used as values
    fieldCalls::Dict{String, Vector{Int}}   # x.f(...) => lines
    backslash::Vector{Int}
    adjointProducts::Vector{Int}
    starProducts::Int
    adjoints::Int
    loopDepth::Int
    loops::Int
    spawns::Int
    tokens::Vector{String}
end

struct TypeDef
    repo::String
    file::String
    name::String
    line::Int
    lastLine::Int
    kind::String
    header::String
    fields::Vector{String}
    hasDoc::Bool
end

struct ConstDef
    repo::String
    file::String
    name::String
    line::Int
    text::String
end

const METHODS = Method[]
const TYPES = TypeDef[]
const CONSTS = ConstDef[]
const PUBLIC = Dict{String, Set{String}}()     # repo => names
const INCLUDES = Tuple{String, String, String, Int}[]

function firstLineText(n)::String
    t = text(n)
    i = findfirst('\n', t)
    s = i === nothing ? t : t[1:prevind(t, i)]
    return strip(s)
end

"Signature text: from the definition's start to the body's start."
function signatureText(def)::String
    cs = kids(def)
    sig = cs[1]
    s = replace(text(sig), r"\s+" => " ")
    return length(s) > 400 ? first(s, 400) * " …" : s
end

isInfix(n)::Bool = JS.is_infix_op_call(n)
isPostfix(n)::Bool = JS.is_postfix_op_call(n)
isPrefix(n)::Bool = JS.is_prefix_op_call(n)

function pushLine!(d::Dict{String, Vector{Int}}, key::String, l::Int)::Nothing
    push!(get!(d, key, Int[]), l)
    return nothing
end

"Walk a method's body, recording calls, references, operators and loops."
function walkBody!(m::Method, n, depth::Int, argPosition::Bool)::Nothing
    k = kindstr(n)
    if isleaf(n)
        if k == "Identifier"
            t = text(n)
            argPosition && pushLine!(m.refs, t, line(n))
            push!(m.tokens, t)
        elseif k in ("Integer", "Float", "String", "Char", "BinInt",
                     "HexInt", "OctInt", "Float32", "Bool", "CmdString")
            push!(m.tokens, "LIT")
        else
            push!(m.tokens, k)
        end
        return nothing
    end
    push!(m.tokens, "(" * k)
    cs = kids(n)
    if k == "call" || k == "dotcall"
        if isInfix(n) && length(cs) >= 3
            op = text(cs[2])
            if op == "\\"
                push!(m.backslash, line(n))
            elseif op == "*"
                m.starProducts += 1
                anyAdjoint = any(c -> kindstr(c) == "call" && !isleaf(c) &&
                                     isPostfix(c), cs)
                anyAdjoint && push!(m.adjointProducts, line(n))
            end
            for c in cs
                walkBody!(m, c, depth, true)
            end
        elseif isPostfix(n)
            m.adjoints += 1
            for c in cs
                walkBody!(m, c, depth, true)
            end
        elseif isPrefix(n)
            for c in cs
                walkBody!(m, c, depth, true)
            end
        else
            callee = cs[1]
            nm = calleeName(callee)
            if nm !== nothing
                name, qual = nm
                if qual == ""
                    pushLine!(m.calls, name, line(n))
                else
                    pushLine!(m.qualified, qual * "." * name, line(n))
                    # x.f(...) where x is a value: a field call
                    pushLine!(m.fieldCalls, name, line(n))
                end
                push!(m.tokens, "CALL:" * name)
            else
                walkBody!(m, callee, depth, false)
            end
            for c in cs[2:end]
                walkBody!(m, c, depth, true)
            end
        end
    elseif k == "for" || k == "while"
        iters = 1
        if k == "for" && kindstr(cs[1]) == "iteration"
            iters = max(1, count(c -> kindstr(c) == "in", kids(cs[1])))
        end
        m.loops += 1
        d = depth + iters
        m.loopDepth = max(m.loopDepth, d)
        for c in cs
            walkBody!(m, c, d, true)
        end
    elseif k == "macrocall"
        mn = text(cs[1])
        if occursin("spawn", mn) || occursin("threads", mn) ||
           occursin("sync", mn) || occursin("async", mn)
            m.spawns += 1
        end
        pushLine!(m.calls, startswith(mn, "@") ? mn : "@" * mn, line(n))
        for c in cs[2:end]
            walkBody!(m, c, depth, true)
        end
    elseif k == "kw" || (k == "=" && false)
        # keyword argument: the name is no reference
        length(cs) >= 2 && walkBody!(m, cs[2], depth, true)
    elseif k == "." && length(cs) == 2
        # field access a.b: a is a value, b a field name
        walkBody!(m, cs[1], depth, true)
        push!(m.tokens, "." * text(cs[2]))
    elseif k == "function" || k == "->" || k == "do"
        # nested definitions and closures belong to the enclosing method
        for c in cs
            walkBody!(m, c, depth, true)
        end
    else
        for c in cs
            walkBody!(m, c, depth, true)
        end
    end
    push!(m.tokens, ")")
    return nothing
end

function newMethod(repo, file, def, hasDoc, inStruct)::Union{Nothing, Method}
    cs = kids(def)
    isempty(cs) && return nothing
    nm = signatureName(cs[1])
    nm === nothing && return nothing
    name, qual = nm
    m = Method(length(METHODS) + 1, repo, file, name, qual, line(def),
               lastLine(def), signatureText(def), hasDoc, inStruct,
               Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(),
               Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(),
               Int[], Int[], 0, 0, 0, 0, 0, String[])
    # default values in the signature can call functions too
    walkBody!(m, cs[1], 0, false)
    empty!(m.tokens)
    empty!(m.refs)
    # the definition's own name is no call
    delete!(m.calls, name)
    for c in cs[2:end]
        walkBody!(m, c, 0, true)
    end
    push!(METHODS, m)
    return m
end

function structFields(body)::Vector{String}
    out = String[]
    for c in kids(body)
        k = kindstr(c)
        if k == "::" || k == "Identifier" || k == "const"
            push!(out, replace(text(c), r"\s+" => " "))
        end
    end
    return out
end

function typeName(head)::String
    n = head
    while !isleaf(n) && kindstr(n) in ("<:", "curly", "where")
        n = kids(n)[1]
    end
    return text(n)
end

function walkTop!(repo, file, n, hasDoc::Bool, inStruct::String)::Nothing
    k = kindstr(n)
    isleaf(n) && return nothing
    cs = kids(n)
    if k == "doc"
        for c in cs
            kindstr(c) == "string" && continue
            walkTop!(repo, file, c, true, inStruct)
        end
    elseif k == "function"
        if length(cs) == 1
            # `function f end`
            nm = signatureName(cs[1])
            nm === nothing || push!(METHODS, Method(
                length(METHODS) + 1, repo, file, nm[1], nm[2], line(n),
                lastLine(n), signatureText(n), hasDoc, inStruct,
                Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(),
                Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(),
                Int[], Int[], 0, 0, 0, 0, 0, String[]))
        else
            newMethod(repo, file, n, hasDoc, inStruct)
        end
    elseif k == "struct" || k == "abstract" || k == "primitive"
        head = cs[1]
        name = typeName(head)
        fields = k == "struct" && length(cs) >= 2 ? structFields(cs[2]) :
                 String[]
        mut = k == "struct" && startswith(text(n), "mutable")
        push!(TYPES, TypeDef(repo, file, name, line(n), lastLine(n),
                             mut ? "mutable struct" : k,
                             replace(text(head), r"\s+" => " "), fields,
                             hasDoc))
        if k == "struct" && length(cs) >= 2
            for c in kids(cs[2])
                walkTop!(repo, file, c, false, name)
            end
        end
    elseif k == "const"
        nmNode = cs[1]
        t = firstLineText(n)
        target = nmNode
        while !isleaf(target) && kindstr(target) in ("=", "::", "global")
            target = kids(target)[1]
        end
        push!(CONSTS, ConstDef(repo, file, text(target), line(n),
                               length(t) > 160 ? first(t, 160) * " …" : t))
        # `const f = g` style definitions and closures are rare; skip bodies
    elseif k == "macrocall"
        mn = text(cs[1])
        if occursin("compat", mn) && length(cs) >= 3 &&
           text(cs[2]) == "public"
            names = get!(PUBLIC, repo, Set{String}())
            collectNames!(names, cs[3])
        elseif occursin("doc", mn)
            for c in cs[2:end]
                walkTop!(repo, file, c, true, inStruct)
            end
        else
            for c in cs[2:end]
                walkTop!(repo, file, c, hasDoc, inStruct)
            end
        end
    elseif k == "public" || k == "export"
        names = get!(PUBLIC, repo, Set{String}())
        collectNames!(names, n)
    elseif k == "call"
        nm = calleeName(cs[1])
        if nm !== nothing && nm[1] == "include" && length(cs) >= 2
            push!(INCLUDES, (repo, file, replace(text(cs[2]), "\"" => ""),
                             line(n)))
        end
    elseif k == "module" || k == "toplevel" || k == "block" || k == "if" ||
           k == "let" || k == "begin" || k == "elseif" || k == "else" ||
           k == "for"
        for c in cs
            walkTop!(repo, file, c, false, inStruct)
        end
    elseif k == "="
        # `f(x) = …` is kind function; a plain assignment may hold `x -> …`
        nothing
    end
    return nothing
end

function collectNames!(names::Set{String}, n)::Nothing
    if isleaf(n)
        kindstr(n) == "Identifier" && push!(names, text(n))
        return nothing
    end
    for c in kids(n)
        collectNames!(names, c)
    end
    return nothing
end

function parseFile(path::String)::Any
    src = read(path, String)
    return JS.parseall(JS.SyntaxNode, src; filename = path,
                       ignore_warnings = true)
end

function scanSources()::Nothing
    for repo in REPOS
        srcRoot = joinpath(repo.root, "src")
        for (dir, _, files) in walkdir(srcRoot)
            for f in sort(files)
                endswith(f, ".jl") || continue
                path = joinpath(dir, f)
                rel = relpath(path, repo.root)
                tree = try
                    parseFile(path)
                catch err
                    @warn "parse failed" path err
                    continue
                end
                walkTop!(repo.key, rel, tree, false, "")
            end
        end
    end
    return nothing
end

# --- users outside src: tests and experiments -------------------------------

const OUTSIDE = Dict{String, Dict{String, Int}}()   # "Q:test" => name=>count

function collectCalls!(counts::Dict{String, Int}, n)::Nothing
    if isleaf(n)
        if kindstr(n) == "Identifier"
            t = text(n)
            counts[t] = get(counts, t, 0) + 1
        end
        return nothing
    end
    for c in kids(n)
        collectCalls!(counts, c)
    end
    return nothing
end

function scanOutside()::Nothing
    for repo in REPOS, sub in ("test", "experiments", "docs")
        root = joinpath(repo.root, sub)
        isdir(root) || continue
        counts = get!(OUTSIDE, repo.key * ":" * sub, Dict{String, Int}())
        for (dir, _, files) in walkdir(root)
            occursin("results", dir) && continue
            for f in files
                endswith(f, ".jl") || continue
                tree = try
                    parseFile(joinpath(dir, f))
                catch
                    continue
                end
                collectCalls!(counts, tree)
            end
        end
    end
    return nothing
end

# --- output -----------------------------------------------------------------

esc(s)::String = replace(replace(String(s), '\t' => ' '), '\n' => ' ')

function joinLines(d::Dict{String, Vector{Int}})::String
    parts = String[]
    for k in sort(collect(keys(d)))
        push!(parts, k * "@" * join(d[k], ","))
    end
    return join(parts, " ")
end

function writeAll(out::String)::Nothing
    mkpath(out)
    defined = Dict{String, Vector{Int}}()
    for m in METHODS
        push!(get!(defined, m.repo * ":" * m.name, Int[]), m.id)
    end
    names = Set(m.name for m in METHODS)
    open(joinpath(out, "methods.tsv"), "w") do io
        println(io, join(["id", "repo", "file", "name", "qualifier", "line",
                          "lastLine", "lines", "hasDoc", "inStruct",
                          "loopDepth", "loops", "spawns", "backslash",
                          "adjointProducts", "starProducts", "adjoints",
                          "tokens", "signature"], '\t'))
        for m in METHODS
            println(io, join([m.id, m.repo, m.file, m.name, m.qualifier,
                              m.line, m.lastLine, m.lastLine - m.line + 1,
                              m.hasDoc, m.inStruct, m.loopDepth, m.loops,
                              m.spawns, join(m.backslash, ","),
                              join(m.adjointProducts, ","), m.starProducts,
                              m.adjoints, length(m.tokens),
                              esc(m.signature)], '\t'))
        end
    end
    # edges: method -> name, resolved against the definitions
    open(joinpath(out, "edges.tsv"), "w") do io
        println(io, join(["from", "fromRepo", "fromFile", "fromName", "kind",
                          "toRepo", "toName", "count", "lines"], '\t'))
        for m in METHODS
            for (callee, ls) in m.calls
                for r in ("Q", "P")
                    haskey(defined, r * ":" * callee) || continue
                    # P's unqualified names resolve in P; Q's in Q
                    r == m.repo || continue
                    println(io, join([m.id, m.repo, m.file, m.name, "call", r,
                                      callee, length(ls), join(ls, ",")],
                                     '\t'))
                end
            end
            for (q, ls) in m.qualified
                parts = split(q, '.')
                mod, callee = join(parts[1:end-1], "."), String(parts[end])
                target = if mod in ("Quad", "Quadratics", "Q")
                    "Q"
                elseif mod in ("DualSolve", "DS", "SubsetSumPlayground",
                               "SSP", "Dual")
                    "P"
                else
                    ""
                end
                target == "" && continue
                haskey(defined, target * ":" * callee) || continue
                println(io, join([m.id, m.repo, m.file, m.name, "qualified",
                                  target, callee, length(ls), join(ls, ",")],
                                 '\t'))
            end
            for (r, ls) in m.refs
                haskey(m.calls, r) && continue
                (startswith(r, "_") || endswith(r, "!")) || continue
                haskey(defined, m.repo * ":" * r) || continue
                r == m.name && continue
                println(io, join([m.id, m.repo, m.file, m.name, "ref",
                                  m.repo, r, length(ls), join(ls, ",")],
                                 '\t'))
            end
        end
    end
    open(joinpath(out, "external.tsv"), "w") do io
        println(io, join(["id", "repo", "file", "name", "line", "external",
                          "qualifiedExternal", "watch"], '\t'))
        for m in METHODS
            ext = Dict{String, Vector{Int}}()
            for (c, ls) in m.calls
                haskey(defined, m.repo * ":" * c) && continue
                ext[c] = ls
            end
            qext = Dict{String, Vector{Int}}()
            for (q, ls) in m.qualified
                parts = split(q, '.')
                mod = join(parts[1:end-1], ".")
                mod in ("Quad", "Quadratics") && continue
                # keep module-qualified calls only (capitalized qualifier)
                isempty(mod) && continue
                isuppercase(first(mod)) || continue
                qext[q] = ls
            end
            watch = Dict{String, Vector{Int}}()
            for (c, ls) in ext
                c in WATCH && (watch[c] = ls)
            end
            for (q, ls) in qext
                parts = split(q, '.')
                (String(parts[end]) in WATCH || parts[1] in
                 ("LinearAlgebra", "BLAS", "LAPACK")) && (watch[q] = ls)
            end
            for (r, ls) in m.refs
                r in ("I", "Hermitian", "Symmetric", "Diagonal",
                      "UpperTriangular", "LowerTriangular") || continue
                haskey(watch, r) || (watch[r] = ls)
            end
            println(io, join([m.id, m.repo, m.file, m.name, m.line,
                              joinLines(ext), joinLines(qext),
                              joinLines(watch)], '\t'))
        end
    end
    open(joinpath(out, "types.tsv"), "w") do io
        println(io, join(["repo", "file", "name", "line", "lastLine", "kind",
                          "hasDoc", "nfields", "header", "fields"], '\t'))
        for t in TYPES
            println(io, join([t.repo, t.file, t.name, t.line, t.lastLine,
                              t.kind, t.hasDoc, length(t.fields),
                              esc(t.header), esc(join(t.fields, " | "))],
                             '\t'))
        end
    end
    open(joinpath(out, "consts.tsv"), "w") do io
        println(io, join(["repo", "file", "name", "line", "text"], '\t'))
        for c in CONSTS
            println(io, join([c.repo, c.file, c.name, c.line, esc(c.text)],
                             '\t'))
        end
    end
    open(joinpath(out, "public.tsv"), "w") do io
        for (r, s) in PUBLIC, n in sort(collect(s))
            println(io, r, '\t', n)
        end
    end
    open(joinpath(out, "includes.tsv"), "w") do io
        for (r, f, inc, l) in INCLUDES
            println(io, join([r, f, inc, l], '\t'))
        end
    end
    open(joinpath(out, "outside.tsv"), "w") do io
        println(io, join(["where", "name", "count"], '\t'))
        for (w, counts) in OUTSIDE
            for (n, c) in counts
                n in names || continue
                println(io, join([w, n, c], '\t'))
            end
        end
    end
    open(joinpath(out, "tokens.tsv"), "w") do io
        for m in METHODS
            println(io, m.id, '\t', join(m.tokens, ' '))
        end
    end
    return nothing
end

function main()::Nothing
    out = length(ARGS) >= 1 ? ARGS[1] : "out"
    scanSources()
    scanOutside()
    writeAll(out)
    println("methods: ", length(METHODS), "  types: ", length(TYPES),
            "  consts: ", length(CONSTS))
    for r in getfield.(REPOS, :key)
        println(r, ": methods ", count(m -> m.repo == r, METHODS),
                ", names ", length(Set(m.name for m in METHODS
                                       if m.repo == r)),
                ", public ", length(get(PUBLIC, r, Set{String}())))
    end
    return nothing
end

main()
