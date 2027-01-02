# Check that GitHub typesets the math of Markdown files as written (CLAUDE.md,
# Style): print every formula it would not, with its file, line and reason,
# and every page whose math is over GitHub's budget, with its cost, and exit
# with status 1 if there is one of either. A file stands for its document: the
# front page and the pages in the directory of the same name beside it
# (`pages`). With no files it checks every Markdown file under docs/ of the
# repository it is run from:
#
#     julia docs/checkMath.jl [file.md …]
#
# GitHub runs Markdown over inline $…$ before it typesets the span: an
# underscore after a brace or bracket can pair with a later one as emphasis
# (which eats both and cancels every span between them), a backslash before
# punctuation (\, \{ \;) is dropped, and < and > are escaped twice. Its code
# form $`…`$ is left alone, so a span holding any of these is written in it
# (< and > as \lt and \gt). GitHub also leaves untypeset a span inside
# single-star emphasis, a span ending in ) right before a ), and a $ after a
# letter, digit, slash or dash or before a letter or digit. In either form it
# does not see the closing $ of a span that ends single-star or underscore
# emphasis or a link's text (*… $`…`$*), and the code form's opening then pairs
# with the paragraph's next `$ and swallows what lies between; something after
# the span, if only a period, mends it. A $ closing a plain span right before a
# backtick is read as the opening of a code form, and the code form ends on the
# line where it opens. Inside a list item GitHub shows a fenced math block as
# code as soon as an item of the list holds inline math, so a displayed formula
# there is the code form in display style on a line of its own
# ($`\displaystyle …`$). GitHub's page script refuses
# a formula that holds one of a few macros (`refusedMacros`), and typesets only
# so much math on a page (`pageBudget`), so a long document is split into pages
# at its headings. test/test_manual.jl runs this check on the manual and the
# developer notes.
module CheckMath

const punctuation = "!\"#\$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

# What GitHub's page script (its math-renderer element, read on 2027-01-02)
# lets a page hold: a formula costs 1 and 1 more for each { in it (`cost`), and
# once the page's sum is over this budget, that formula and every later one
# show "Unable to render expression" in their place. A formula that costs more
# than 1000 by itself is refused as well.
const pageBudget = 2000

# The macros the same script refuses: a formula whose text holds a backslash
# and one of these names is not typeset (so neither is one with
# \operatornamewithlimits). \mathrm stands in for \operatorname.
const refusedMacros = ("DeclareMathOperator", "DeclarePairedDelimiters",
                       "renewtagform", "newtagform", "colorbox", "fcolorbox",
                       "hphantom", "vphantom", "phantom", "operatorname",
                       "Newextarrow", "definecolor", "mathchoice", "unicode",
                       "mmlToken")

"""
    spans(text) -> Vector of (form, first, last, content, line)

The math spans of a Markdown text outside its code: `form` is `:inline`
(`\$…\$`), `:code` (`\$\`…\`\$`) or `:display` (`\$\$…\$\$`), `first` and
`last` the indices of the opening and the closing delimiter's first
characters.
"""
function spans(text::AbstractString)::Vector{NamedTuple}
    found = NamedTuple[]
    for (from, to) in prose(text)
        i = from
        while i <= to
            c = text[i]
            if c == '\\'
                i = nextind(text, nextind(text, i))
            elseif c == '`'
                i = skipCode(text, i, to)
            elseif c == '$'
                span = mathAt(text, i, to)
                if span === nothing
                    i = nextind(text, i)
                else
                    push!(found, span)
                    i = nextind(text, span.last +
                                      (span.form === :inline ? 0 : 1))
                end
            else
                i = nextind(text, i)
            end
        end
    end
    return found
end

"""
    formulas(text) -> Vector of (form, first, last, content, line)

Every formula GitHub typesets in a Markdown text, in order: its `spans` and
its fenced ```` ```math ```` blocks, whose `form` is `:fenced`, with `first`
and `last` the indices of the block's first and last characters.
"""
function formulas(text::AbstractString)::Vector{NamedTuple}
    found = spans(text)
    for block in fencedBlocks(text)
        block.language == "math" || continue
        line = count(==('\n'), SubString(text, 1, block.first)) + 1
        push!(found, (form = :fenced, first = block.first, last = block.last,
                      content = block.content, line = line))
    end
    return sort!(found; by = s -> s.first)
end

"""
    cost(text) -> Int

What the formulas of a Markdown text take of GitHub's budget for a page,
`pageBudget`: 1 for each and 1 more for each `{` in it.
"""
function cost(text::AbstractString)::Int
    return sum(s -> 1 + count(==('{'), s.content), formulas(text); init = 0)
end

"""
    pages(file) -> Vector of paths

The pages of the document whose front page is `file`, in order: the front page
and the Markdown files of the directory of the same name beside it, sorted by
name (`docs/manual.md`, then `docs/manual/*.md`).
"""
function pages(file::AbstractString)::Vector{String}
    directory = first(splitext(file))
    isdir(directory) || return [file]
    return [file; filter(endswith(".md"), readdir(directory; join = true))]
end

"""
    findings(text) -> Vector of (line, reason, span)

The formulas of a Markdown text that GitHub would not typeset as written, each
with the first reason found.
"""
function findings(text::AbstractString)::Vector{NamedTuple}
    found = NamedTuple[]
    for s in formulas(text)
        reason = macroTrouble(s)
        if reason === nothing && s.form === :fenced
            reason = fenceTrouble(text, s)
        end
        if reason === nothing && s.form in (:inline, :code)
            reason = delimiterTrouble(text, s)
        end
        if reason === nothing && s.form === :inline
            reason = contentTrouble(text, s)
        end
        reason === nothing && continue
        push!(found, (line = s.line, reason = reason, span = s.content))
    end
    return found
end

# The ranges of a text outside its fenced code blocks.
function prose(text::AbstractString)::Vector{Tuple{Int, Int}}
    ranges = Tuple{Int, Int}[]
    from = firstindex(text)
    for block in fencedBlocks(text)
        push!(ranges, (from, prevind(text, block.first)))
        from = nextind(text, block.last)
    end
    push!(ranges, (from, lastindex(text)))
    return [(a, b) for (a, b) in ranges if a <= b]
end

# The fenced code blocks of a text, (first, last, language, content): the
# indices of the block's first and last characters (its closing line's end,
# or the text's where nothing closes it), the word after its opening fence
# and the text between its fences.
function fencedBlocks(text::AbstractString)::Vector{NamedTuple}
    blocks = NamedTuple[]
    fence = ""
    language = ""
    opening = inside = position = firstindex(text)
    for line in eachsplit(text, '\n'; keepempty = true)
        stripped = lstrip(line, ' ')
        indent = length(line) - length(stripped)
        next = position + ncodeunits(line) + 1
        if isempty(fence)
            m = match(r"^(`{3,}|~{3,})\s*(\S*)", stripped)
            if m !== nothing && indent <= 3
                fence, language = m.captures
                opening, inside = position, next
            end
        elseif match(Regex("^\\Q$(fence[1])\\E{$(length(fence)),}\\s*\$"),
                     stripped) !== nothing
            push!(blocks, (first = opening,
                           last = min(next - 1, lastindex(text)),
                           language = language,
                           content = text[inside:prevind(text, position)]))
            fence = ""
        end
        position = next
    end
    isempty(fence) ||
        push!(blocks, (first = opening, last = lastindex(text),
                       language = language, content = text[inside:end]))
    return blocks
end

# The index after the code span that starts at i (or after its backticks if
# nothing closes it).
function skipCode(text::AbstractString, i::Int, to::Int)::Int
    j = i
    while j <= to && text[j] == '`'
        j = nextind(text, j)
    end
    run = j - i
    pattern = Regex("(?<!`)`{$run}(?!`)")
    m = findnext(pattern, text, j)
    return m === nothing || last(m) > to ? j : nextind(text, last(m))
end

# The math span whose opening delimiter is at i, if one closes before `to`
# and, for inline math, before a blank line.
function mathAt(text::AbstractString, i::Int,
                to::Int)::Union{NamedTuple, Nothing}
    line = count(==('\n'), SubString(text, firstindex(text), i)) + 1
    next = nextind(text, i)
    if next <= to && text[next] == '$'
        close = findnext("\$\$", text, nextind(text, next))
        (close === nothing || first(close) > to) && return nothing
        return (form = :display, first = i, last = first(close),
                content = text[nextind(text, next):prevind(text, first(close))],
                line = line)
    elseif next <= to && text[next] == '`'
        close = findnext("`\$", text, nextind(text, next))
        (close === nothing || first(close) > to) && return nothing
        return (form = :code, first = i, last = first(close),
                content = text[nextind(text, next):prevind(text, first(close))],
                line = line)
    end
    j = next
    while j <= to
        c = text[j]
        if c == '\\'
            j = nextind(text, nextind(text, j))
            continue
        end
        c == '$' && return (form = :inline, first = i, last = j,
                            content = text[next:prevind(text, j)],
                            line = line)
        if c == '\n'
            k = nextind(text, j)
            k <= to && text[k] == '\n' && return nothing
        end
        j = nextind(text, j)
    end
    return nothing
end

# The macro for which GitHub's script refuses a formula.
function macroTrouble(s::NamedTuple)::Union{String, Nothing}
    for name in refusedMacros
        occursin("\\" * name, s.content) &&
            return "the macro \\$name, which GitHub refuses"
    end
    return nothing
end

# Why GitHub would show a fenced math block as code: in a list item (an
# indented fence) it does, where an item of the list holds inline math.
function fenceTrouble(text::AbstractString,
                      s::NamedTuple)::Union{String, Nothing}
    text[s.first] == ' ' &&
        return "a fenced math block in a list item, which GitHub shows as " *
               "code beside inline math"
    return nothing
end

# Why GitHub would not see a span's delimiters where they stand.
function delimiterTrouble(text::AbstractString,
                          s::NamedTuple)::Union{String, Nothing}
    before = s.first > firstindex(text) ? text[prevind(text, s.first)] : '\n'
    closing = s.form === :code ? nextind(text, s.last) : s.last
    after = closing < lastindex(text) ? text[nextind(text, closing)] : '\n'
    s.form === :code && '\n' in s.content &&
        return "a code form over two lines"
    isspace(before) || before in "([`*" ||
        return "a \$ after '$before' opens no math"
    (isletter(after) || isdigit(after)) &&
        return "a \$ before '$after' closes no math"
    rest = SubString(text, nextind(text, closing))
    s.form === :inline && after == '`' &&
        return "a closing \$ before a backtick opens a code form"
    startswith(rest, "](") && return "a span that ends a link's text"
    for mark in ('*', '_')
        after == mark && !startswith(rest, mark^2) &&
            insideEmphasis(text, s, mark) &&
            return "a span that ends $mark…$mark emphasis"
    end
    s.form === :inline && !isempty(s.content) &&
        (isspace(first(s.content)) || isspace(last(s.content))) &&
        return "a space inside a delimiter"
    if '|' in s.content
        start = something(findprev('\n', text, s.first), 0) + 1
        startswith(lstrip(text[start:s.first]), '|') &&
            return "a | inside a table's cell"
    end
    return nothing
end

# What GitHub's Markdown would do to a span's content, written $…$.
function contentTrouble(text::AbstractString,
                        s::NamedTuple)::Union{String, Nothing}
    c = s.content
    '*' in c && return "a * that can pair as emphasis"
    previous = ' '
    for (k, ch) in pairs(c)
        if ch == '_'
            next = k < lastindex(c) ? c[nextind(c, k)] : ' '
            !(isletter(previous) || isdigit(previous)) && !isspace(next) &&
                return "an underscore after '$previous' that can open emphasis"
        elseif previous == '\\' && ch in punctuation
            return "a backslash before '$ch' that Markdown drops"
        end
        previous = (previous == '\\' && ch == '\\') ? ' ' : ch
    end
    ('<' in c || '>' in c) && return "a < or > that GitHub escapes twice"
    endswith(c, ')') && s.last < lastindex(text) &&
        text[nextind(text, s.last)] == ')' &&
        return "a ) before the closing \$ and after it"
    insideEmphasis(text, s, '*') &&
        return "single-star emphasis around the span"
    return nothing
end

# Whether emphasis by single marks, stars or underscores, is open where a span
# starts: an odd number of them before it in its block, outside code (and, for
# underscores, outside math and words, whose underscores are subscripts and
# names).
function insideEmphasis(text::AbstractString, s::NamedTuple, mark::Char)::Bool
    start = blockStart(text, s.first)
    before = replace(text[start:prevind(text, s.first)],
                     r"`[^`]*`" => "", r"^\s*\*\s" => "")
    mark == '*' && return isodd(count(r"(?<!\*)\*(?!\*)", before))
    return isodd(count(r"(?<![_\w])_(?!_)|(?<!_)_(?![_\w])",
                       replace(before, r"\$[^$]*\$" => "")))
end

# Where the block that holds index i starts: the start of its line, or of the
# earliest line above it that no blank line, list item, heading, quote, table
# row or fence separates from it (emphasis runs over the lines of a paragraph
# and no further).
function blockStart(text::AbstractString, i::Int)::Int
    opens = r"^\s*([-*+] |\d+[.)] |#|>|\||```|~~~)"
    start = something(findprev('\n', text, i), 0) + 1
    while start > firstindex(text)
        line = SubString(text, start, something(findnext('\n', text, start),
                                                lastindex(text) + 1) - 1)
        occursin(opens, line) && break
        above = something(findprev('\n', text, start - 2), 0) + 1
        isempty(strip(SubString(text, above, start - 2))) && break
        start = above
    end
    return start
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    files = isempty(ARGS) ?
        [joinpath(dir, f) for (dir, _, names) in walkdir("docs")
         for f in names if endswith(f, ".md")] :
        unique(reduce(vcat, CheckMath.pages.(ARGS)))
    total = 0
    over = 0
    for file in files
        text = read(file, String)
        for f in CheckMath.findings(text)
            global total += 1
            println(file, ":", f.line, ": ", f.reason, ": ", f.span)
        end
        cost = CheckMath.cost(text)
        if cost > CheckMath.pageBudget
            global over += 1
            println(file, ": its math costs ", cost, ", over GitHub's ",
                    CheckMath.pageBudget, " for a page")
        end
    end
    println(total, total == 1 ? " span" : " spans",
            " that GitHub would not typeset as written")
    println(over, over == 1 ? " page" : " pages", " over GitHub's budget")
    exit(total == 0 && over == 0 ? 0 : 1)
end
