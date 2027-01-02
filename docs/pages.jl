# Keep the pages of a document in step with its front page (CLAUDE.md, Style).
# A document of docs/ is a front page, `name.md`, and its pages in the
# directory `name/` beside it. The front page's contents list the pages in
# order, each as a link with its title, and a chapter on several pages has a
# line of its own above them (`- 6\. Its title`: the period escaped, or
# Markdown reads a numbered list). That list is written by hand; this script
# writes what follows from it:
#
# - the navigation line that opens and closes every page: the front page,
#   the chapter and the page's place in it, and the pages before and after;
# - in the contents, under each page, its `###` headings as links, and the
#   bold lead-ins of its paragraphs where the contents say they list them
#   (those of its items, for a page that is one list).
#
# So a page is added, renamed or moved by its line in the contents, and a
# heading or a lead-in added to a page asks for this script again:
#
#     julia docs/pages.jl [--check] [front.md …]
#
# With no files it takes docs/manual.md, docs/developer-notes.md and
# docs/plans/plan.md of the repository it is run from. With --check it writes
# nothing, prints the files that would change and exits with status 1 if
# there is one; test/test_manual.jl holds the three documents to it.
module Pages

# The sentence with which a front page's contents say that they list the
# lead-ins of the pages' paragraphs beside their headings.
const listsLeadIns = "the bold lead-ins of its paragraphs"

"""
    refresh(front; write = true) -> Vector of paths

The files of the document whose front page is `front` that are out of step
with its contents' list of pages, in order: pages whose navigation lines
differ from what the list gives, and the front page where the lines under a
page differ from the page's headings (and lead-ins). With `write` they are
written anew. Throws an error where the list and the pages' directory do not
hold the same files.
"""
function refresh(front::AbstractString; write::Bool = true)::Vector{String}
    text = read(front, String)
    directory = first(splitext(front))
    listed = pagesListed(text, basename(directory))
    onDisk = sort(filter(endswith(".md"), readdir(directory)))
    sort([p.file for p in listed]) == onDisk ||
        error("the contents of $front and the files of $directory differ: " *
              join(symdiff([p.file for p in listed], onDisk), ", "))
    changed = String[]
    bodies = String[]
    up = relpath(front, directory)
    title = documentTitle(text, directory, listed)
    for (k, page) in enumerate(listed)
        path = joinpath(directory, page.file)
        old = read(path, String)
        body = pageBody(old)
        push!(bodies, body)
        line = navigation(listed, k, title, up)
        new = line * "\n\n" * body * "\n\n" * line * "\n"
        new == old && continue
        push!(changed, path)
        write && Base.write(path, new)
    end
    new = withEntries(text, listed, bodies, basename(directory))
    if new != text
        pushfirst!(changed, String(front))
        write && Base.write(front, new)
    end
    return changed
end

"""
    pagesListed(text, name) -> Vector of (file, title, line, indent, chapter,
                                          place, of)

The pages that a front page's text lists, in order: each line of its lists
that is nothing but a link into the directory `name`, with the link's text
for `title`, its `line` in the text and its `indent`. A page under a line
without a link that opens with a number (a chapter on several pages) has
that number for `chapter` and its `place` among the `of` pages there; any
other page has `chapter` 0.
"""
function pagesListed(text::AbstractString,
                     name::AbstractString)::Vector{NamedTuple}
    entry = Regex("^( *)- \\[(.+)\\]\\(\\Q$name\\E/([^)#]+\\.md)\\)\$")
    found = NamedTuple[]
    chapter, members = 0, Int[]
    close!() = (for (k, i) in enumerate(members)
                    found[i] = merge(found[i], (; place = k,
                                                of = length(members)))
                end; empty!(members))
    for (n, line) in enumerate(split(text, '\n'))
        m = match(entry, line)
        if m === nothing
            heads = match(r"^- (\d+)\\?\. ", line)
            heads === nothing || (close!(); chapter = parse(Int, heads[1]))
            startswith(line, " ") || heads !== nothing || (close!();
                                                           chapter = 0)
            continue
        end
        indent = length(m[1])
        indent == 0 && (close!(); chapter = 0)
        push!(found, (file = String(m[3]), title = String(m[2]), line = n,
                      indent = indent, chapter = chapter, place = 1, of = 1))
        chapter > 0 && push!(members, length(found))
    end
    close!()
    return found
end

"""
    navigation(listed, k, title, up) -> String

The navigation line of page `k` of the pages `listed`: a link to the front
page (`title`, at `up` from the pages), the chapter and the page's place in
it where the chapter has several pages, and links to the pages before and
after.
"""
function navigation(listed::Vector{NamedTuple}, k::Int,
                    title::AbstractString, up::AbstractString)::String
    page = listed[k]
    parts = ["[$title]($up)"]
    page.of > 1 &&
        push!(parts, "§$(page.chapter), page $(page.place) of $(page.of)")
    k > 1 && push!(parts, "previous: [$(listed[k - 1].title)]" *
                          "($(listed[k - 1].file))")
    k < length(listed) && push!(parts, "next: [$(listed[k + 1].title)]" *
                                       "($(listed[k + 1].file))")
    return join(parts, " · ")
end

"""
    entriesOf(body, link, leadIns) -> Vector of String

What the contents list under a page with the text `body` at `link`: a link
to each `###` heading (its text alone where it holds a formula, which
GitHub does not typeset at the end of a link's text), and with `leadIns`
the bold lead-ins that open its paragraphs, after the heading they stand
under. A page that has neither, a list of items, is listed by the bold
lead-ins of its items.
"""
function entriesOf(body::AbstractString, link::AbstractString,
                   leadIns::Bool)::Vector{String}
    entries = [("", String[])]
    items = String[]
    previous = ""
    for line in proseLines(body)
        if startswith(line, "### ")
            heading = line[5:end]
            head = occursin('$', heading) ? String(heading) :
                   "[$heading]($link#$(anchor(heading)))"
            push!(entries, (head, String[]))
        elseif leadIns && startswith(line, "**") && isempty(previous)
            m = match(r"^\*\*(.+?)\*\*", line)
            m === nothing || push!(entries[end][2], rstrip(m[1], ['.', ':']))
        elseif leadIns
            m = match(r"^(?:- |\d+\. )\*\*(.+?)\*\*", line)
            m === nothing || push!(items, rstrip(m[1], ['.', ':']))
        end
        previous = line
    end
    listed = [head * (isempty(head) || isempty(leads) ? "" : ": ") *
              join(leads, " · ")
              for (head, leads) in entries
              if !isempty(head) || !isempty(leads)]
    return isempty(listed) && !isempty(items) ? [join(items, " · ")] : listed
end

# A front page's text with the lines under each listed page made anew from
# the pages' texts: the more indented list lines that follow the page's own.
function withEntries(text::AbstractString, listed::Vector{NamedTuple},
                     bodies::Vector{String}, name::AbstractString)::String
    lines = split(text, '\n')
    leadIns = occursin(listsLeadIns, text)
    out = String[]
    skip = 0
    at = Dict(p.line => k for (k, p) in enumerate(listed))
    for (n, line) in enumerate(lines)
        if skip > 0
            skip -= 1
            continue
        end
        push!(out, line)
        haskey(at, n) || continue
        page = listed[at[n]]
        pad = " "^(page.indent + 2)
        while n + skip < length(lines) &&
              startswith(lines[n + skip + 1], pad * "- ")
            skip += 1
        end
        link = "$name/$(page.file)"
        append!(out, pad * "- " * e
                for e in entriesOf(bodies[at[n]], link, leadIns))
    end
    return join(out, '\n')
end

# A page's text without the navigation lines that open and close it.
function pageBody(text::AbstractString)::String
    lines = split(rstrip(text, '\n'), '\n')
    isNavigation(l) = startswith(l, "[") && occursin("](../", l)
    !isempty(lines) && isNavigation(first(lines)) && popfirst!(lines)
    !isempty(lines) && isNavigation(last(lines)) && pop!(lines)
    return String(strip(join(lines, '\n'), '\n'))
end

# The text of the link to the front page in the pages' navigation lines: as
# the first page has it, and the front page's own title for a document whose
# pages have none yet.
function documentTitle(text::AbstractString, directory::AbstractString,
                       listed::Vector{NamedTuple})::String
    if !isempty(listed)
        m = match(r"^\[([^\]]+)\]\(\.\./",
                  readline(joinpath(directory, first(listed).file)))
        m === nothing || return String(m[1])
    end
    m = match(r"^# (.+)$"m, text)
    return m === nothing ? basename(directory) : String(m[1])
end

# The lines of a text outside its fenced code blocks.
function proseLines(text::AbstractString)::Vector{SubString{String}}
    lines = SubString{String}[]
    fence = ""
    for line in split(String(text), '\n')
        stripped = lstrip(line, ' ')
        if isempty(fence)
            m = match(r"^(`{3,}|~{3,})", stripped)
            if m !== nothing && length(line) - length(stripped) <= 3
                fence = m[1]
            else
                push!(lines, line)
            end
        elseif match(Regex("^\\Q$(fence[1])\\E{$(length(fence)),}\\s*\$"),
                     stripped) !== nothing
            fence = ""
        end
    end
    return lines
end

# GitHub's anchor of a heading: lower case, letters, digits, underscores,
# hyphens and spaces kept, and the spaces made hyphens.
anchor(heading::AbstractString)::String =
    replace(replace(lowercase(heading), r"[^\w\- ]" => ""), " " => "-")

end

if abspath(PROGRAM_FILE) == @__FILE__
    check = "--check" in ARGS
    fronts = filter(!=("--check"), ARGS)
    isempty(fronts) &&
        (fronts = [joinpath("docs", "manual.md"),
                   joinpath("docs", "developer-notes.md"),
                   joinpath("docs", "plans", "plan.md")])
    changed = reduce(vcat, [Pages.refresh(f; write = !check) for f in fronts];
                     init = String[])
    foreach(println, changed)
    println(length(changed), length(changed) == 1 ? " file" : " files",
            check ? " out of step with the contents" : " written")
    exit(check && !isempty(changed) ? 1 : 0)
end
