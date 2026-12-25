#!/usr/bin/env bash
# Fails when the committed libopus-sys/opus differs from the pinned upstream commit.
#
# With a checkout of upstream as its argument, it prints EXPECTED for PINNED and every file that
# differs.
set -euo pipefail

PINNED=02ba31e11009478dfde4a0604f2e56a8cefd7548
EXPECTED=50e7e5511175c46e9d94e4691c36b840364cd946

vendored="$(git -C "$(dirname "$0")/.." ls-tree -r HEAD:libopus-sys/opus)"

if [ $# -gt 0 ]; then
  # The vendored tree leaves these paths out.
  upstream="$(git -C "$1" ls-tree -r "$PINNED" |
    grep -vE $'\t((\.github|doc|scripts|training)/|(\.gitignore|\.gitmodules|update_version)$)')"
  echo "EXPECTED=$(git hash-object --stdin <<< "$upstream")"
  { diff <(echo "$upstream") <(echo "$vendored") || true; } |
    awk -F '\t' '/^[<>]/ { print $2 }' | sort -u
  exit
fi

if [ "$(git hash-object --stdin <<< "$vendored")" != "$EXPECTED" ]; then
  echo "error: libopus-sys/opus differs from upstream commit $PINNED." >&2
  echo "Run scripts/check_vendored_opus.sh with a checkout of upstream to list the files." >&2
  echo "After a sync, set PINNED and then EXPECTED to the value it prints." >&2
  exit 1
fi
echo "libopus-sys/opus equals upstream commit $PINNED."
