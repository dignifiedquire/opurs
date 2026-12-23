#!/usr/bin/env bash
set -euo pipefail

# Runs the opurs-tools benchmarks that match a filter, and fails if there are none.
#
# Usage: ./scripts/bench_smoke.sh BENCH FILTER

log=$(mktemp)
trap 'rm -f "$log"' EXIT
cargo bench -p opurs-tools --bench "$1" -- --warm-up-time 1 --measurement-time 2 "$2" | tee "$log"
if ! grep -q 'time: ' "$log"; then
    echo "error: no benchmark of $1 matches $2" >&2
    exit 1
fi
