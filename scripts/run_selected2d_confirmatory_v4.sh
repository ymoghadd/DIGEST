#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec python "$repo_root/scripts/run_selected2d_confirmatory_v4.py" "$@"
