#!/usr/bin/env bash
# Fails when src/ uses the `unsafe` keyword more or less often than the committed number.
set -euo pipefail

EXPECTED=111

cd "$(dirname "$0")/.."

# The sed call drops comments, and `-w` skips the name of the `unsafe_code` lint.
count="$(find src -name '*.rs' -exec sed 's://.*::' {} + | { grep -ow unsafe || true; } | wc -l | tr -d ' ')"

if [ "$count" -gt "$EXPECTED" ]; then
  echo "error: src/ has $count uses of \`unsafe\`, and $EXPECTED are allowed." >&2
  echo "Remove the new ones. If one is needed, raise EXPECTED in scripts/check_unsafe_count.sh and" >&2
  echo "give the reason in the commit message." >&2
  exit 1
fi
if [ "$count" -lt "$EXPECTED" ]; then
  echo "error: src/ is down to $count uses of \`unsafe\` from $EXPECTED." >&2
  echo "Lower EXPECTED in scripts/check_unsafe_count.sh to $count, so that they cannot come back." >&2
  exit 1
fi
echo "src/ has $count uses of \`unsafe\`, as committed."
