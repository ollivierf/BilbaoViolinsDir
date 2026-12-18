#!/usr/bin/env bash
# Sync data/results between this machine and mesu (code goes through git, not this script).
# Usage:
#   scripts/sync_results.sh pull [subdir]   # mesu -> local  (default subdir: results)
#   scripts/sync_results.sh push [subdir]   # local -> mesu  (default subdir: data)
#   Add DRY=1 for a dry run:  DRY=1 scripts/sync_results.sh pull
set -euo pipefail

REMOTE="${MESU_HOST:-ollivief@mesu.sorbonne-universite.fr}"
REMOTE_ROOT="${MESU_ROOT:-Projets/BilbaoViolinsDir}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mode="${1:-}"
case "$mode" in
  pull) sub="${2:-results}"; src="$REMOTE:$REMOTE_ROOT/$sub/"; dst="$LOCAL_ROOT/$sub/" ;;
  push) sub="${2:-data}";    src="$LOCAL_ROOT/$sub/";          dst="$REMOTE:$REMOTE_ROOT/$sub/" ;;
  *) echo "usage: $0 pull|push [subdir]" >&2; exit 1 ;;
esac

opts=(-avz --partial --progress)
[ "${DRY:-0}" = "1" ] && opts+=(--dry-run)

mkdir -p "$LOCAL_ROOT/$sub"
# No --delete on purpose: never remove files on either side.
rsync "${opts[@]}" "$src" "$dst"
