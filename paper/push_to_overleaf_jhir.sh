#!/bin/bash
# Push the Journal of Healthcare Informatics Research build (./jhir_submission/overleaf)
# to Overleaf through the Overleaf Git bridge.
#
# 1. Rebuild:  python3 scripts/build_jhir.py .
# 2. Push (one line, no angle brackets):
#    OVERLEAF_PROJECT_ID=6ae8f38e031fb8392580293c OVERLEAF_TOKEN=your_token bash push_to_overleaf_jhir.sh
#
# The token comes from Overleaf Account Settings -> Git Integration. The build
# replaces the template's sn-article.tex and adds the section files, bibliography,
# class/style files and figures. Files that exist only in Overleaf are left in place.
# The script shows the changes and asks before pushing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SYNC="$HERE/jhir_submission/overleaf"

: "${OVERLEAF_PROJECT_ID:?Set OVERLEAF_PROJECT_ID=<id from your Overleaf project URL>}"
: "${OVERLEAF_TOKEN:?Set OVERLEAF_TOKEN=<token from Overleaf Account Settings -> Git Integration>}"
[ -f "$SYNC/sn-article.tex" ] || { echo "No $SYNC/sn-article.tex; run: python3 scripts/build_jhir.py ."; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo ">> cloning Overleaf project $OVERLEAF_PROJECT_ID ..."
git clone -q "https://git:${OVERLEAF_TOKEN}@git.overleaf.com/${OVERLEAF_PROJECT_ID}" "$WORK/overleaf"

echo ">> copying JHIR manuscript files ..."
rsync -a \
  --exclude '*.aux' --exclude '*.log' --exclude '*.out' --exclude '*.bbl' --exclude '*.blg' \
  --exclude '*.synctex.gz' --exclude '*.fls' --exclude '*.fdb_latexmk' --exclude '*.pdf' \
  "$SYNC"/ "$WORK/overleaf"/
# Figures are PDFs, so copy the figures folder separately after the *.pdf exclude above.
rsync -a "$SYNC/figures"/ "$WORK/overleaf/figures"/

cd "$WORK/overleaf"
git add -A
if git diff --cached --quiet; then
  echo ">> nothing to push; Overleaf already matches jhir_submission/overleaf."
  exit 0
fi
git status --short
read -r -p ">> push these changes to Overleaf project $OVERLEAF_PROJECT_ID? [y/N] " answer
[ "$answer" = "y" ] || { echo ">> aborted; nothing pushed."; exit 1; }
git commit -q -m "JHIR (Springer Nature sn-jnl) manuscript build"
git push -q
echo ">> pushed. In Overleaf, set the main document to sn-article.tex and compile with pdfLaTeX."
