#!/bin/bash
# Push the Journal of Biomedical Informatics build (./overleaf_sync) to Overleaf
# through the Overleaf Git bridge.
#
# 1. Rebuild the JBI version:   python3 scripts/build_jbi.py .
# 2. Push:                      OVERLEAF_PROJECT_ID=<id> OVERLEAF_TOKEN=<token> bash push_to_overleaf_jbi.sh
#
# The project ID is the hex string in your Overleaf project URL
# (overleaf.com/project/<id>). The token comes from Overleaf Account Settings ->
# Git Integration. Git access requires a paid Overleaf plan.
#
# Subfolders (figures/...) are copied, LaTeX build files are skipped, and files
# that exist only in Overleaf are left in place. The script shows the changes and
# asks before pushing.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SYNC="$HERE/overleaf_sync"

: "${OVERLEAF_PROJECT_ID:?Set OVERLEAF_PROJECT_ID=<id from your Overleaf project URL>}"
: "${OVERLEAF_TOKEN:?Set OVERLEAF_TOKEN=<token from Overleaf Account Settings -> Git Integration>}"
[ -f "$SYNC/main.tex" ] || { echo "No $SYNC/main.tex; run: python3 scripts/build_jbi.py ."; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo ">> cloning Overleaf project $OVERLEAF_PROJECT_ID ..."
git clone -q "https://git:${OVERLEAF_TOKEN}@git.overleaf.com/${OVERLEAF_PROJECT_ID}" "$WORK/overleaf"

echo ">> copying JBI manuscript files ..."
rsync -a \
  --exclude '*.aux' --exclude '*.log' --exclude '*.out' --exclude '*.bbl' --exclude '*.blg' \
  --exclude '*.spl' --exclude '*.synctex.gz' --exclude '*.fls' --exclude '*.fdb_latexmk' \
  --exclude 'main.pdf' \
  "$SYNC"/ "$WORK/overleaf"/

cd "$WORK/overleaf"
git add -A
if git diff --cached --quiet; then
  echo ">> nothing to push; Overleaf already matches overleaf_sync."
  exit 0
fi
git status --short
read -r -p ">> push these changes to Overleaf project $OVERLEAF_PROJECT_ID? [y/N] " answer
[ "$answer" = "y" ] || { echo ">> aborted; nothing pushed."; exit 1; }
git commit -q -m "JBI (elsarticle) manuscript build: Pruned GBDT results and figures"
git push -q
echo ">> pushed. In Overleaf, set the main document to main.tex if it is not already."
