#!/bin/sh
# Render the standalone manuscript with live references to public sources.
set -eu
project_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
out="$project_root/output/pdf"
mkdir -p "$out"
filter=$(mktemp -t pancrispr-links)
trap 'rm -f "$filter"' EXIT
cat > "$filter" <<'LUA'
function Link(link)
  if link.target:match("^https?://") then return link end
  -- Relative evidence links in the editable manuscript belong to the repository.
  -- The stand-alone paper supplies named references to those files as plain text.
  return pandoc.Span(link.content)
end
LUA
cd "$project_root/docs"
pandoc PANCRISPR_LANDMARK_MANUSCRIPT.md --from markdown --pdf-engine=xelatex \
    --lua-filter="$filter" -V 'geometry:margin=0.82in' -V 'mainfont=STIX Two Text' \
    -V fontsize=10pt -V 'colorlinks=true' -V 'urlcolor=teal' \
    -o "$out/pancrispr_landmark_manuscript.pdf"
