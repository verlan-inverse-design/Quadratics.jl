#!/usr/bin/env bash
# documents.sh PREVIOUS HEAD: "true" where every file that differs between
# the two commits is a document, "false" where one is not, or where a commit
# is not at hand. The documents are the Markdown and TeX files of docs/ and
# of the root, and experimental/, which the package does not load and CI
# does not test. On a head that differs so from one whose tests passed, CI
# runs the manual's file alone (.github/workflows/ci.yml): it is the test
# of the documents, the manual's examples and the form of the math in the
# manual and the developer notes.
set -euo pipefail

changed=$(git diff --name-only "$1" "$2" 2>/dev/null) || { echo false; exit 0; }
documents='^(docs/.*\.(md|tex)|[^/]*\.md|experimental/.*)$'
if printf '%s\n' "$changed" | grep -v '^$' | grep -qvE "$documents"; then
  echo false
else
  echo true
fi
