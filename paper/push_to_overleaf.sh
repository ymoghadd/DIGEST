#!/bin/bash
# Sync the finalized paper into your Overleaf project via the Overleaf Git bridge.
#
# One-time setup in Overleaf:
#   Account Settings -> Git Integration -> "Generate token" (copy it).
#   (Git access requires an Overleaf paid plan.)
#
# Run:
#   OVERLEAF_TOKEN=<your-token> bash push_to_overleaf.sh
#
# It clones your project, copies the files from ./overleaf_sync over it,
# commits, and pushes. Overleaf updates automatically.
set -e
PROJECT_ID="6ad684f018107c23855f2a67"
HERE="$(cd "$(dirname "$0")" && pwd)"
SYNC="$HERE/overleaf_sync"
WORK="$(mktemp -d)"

if [ -z "$OVERLEAF_TOKEN" ]; then
  echo "Set OVERLEAF_TOKEN=<token from Overleaf Account Settings -> Git Integration>"; exit 1
fi

echo ">> cloning Overleaf project $PROJECT_ID ..."
git clone "https://git:${OVERLEAF_TOKEN}@git.overleaf.com/${PROJECT_ID}" "$WORK/overleaf"

echo ">> copying finalized files ..."
cp -v "$SYNC"/* "$WORK/overleaf"/

cd "$WORK/overleaf"
git add -A
git commit -m "Revision: honest 23-dataset benchmark rebuild, comprehensive aggregate table, new figures, dropped fabricated tables + biography; 14 pages"
git push

echo ">> done. Check your Overleaf project; it should recompile to 14 pages."
echo ">> NOTE: biography.tex is no longer \\input in 00-main-JBHI.tex; you may delete it in Overleaf."
rm -rf "$WORK"
