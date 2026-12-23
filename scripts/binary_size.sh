#!/usr/bin/env bash
set -euo pipefail

# Prints the stripped sizes of minimal opurs and libopus programs as a Markdown table, for
# Cargo's default release settings with libopus as its autotools build it, and for size-optimized
# settings with libopus as Homebrew builds it, at -Os.

cd "$(dirname "$0")/.."
programs=(size_baseline size_opurs size_libopus size_opurs_decoder size_libopus_decoder)

measure() {
    local name=$1 build=$2
    shift 2
    local dir="${CARGO_TARGET_DIR:-target}/binary-size-$name"
    local args=()
    for program in "${programs[@]}"; do
        args+=(--example "$program")
    done
    env "$@" CARGO_TARGET_DIR="$dir" CARGO_PROFILE_RELEASE_DEBUG=false \
        CARGO_PROFILE_RELEASE_STRIP=true \
        ./scripts/shipped_flags.sh "$build" cargo build -q --release -p opurs-tools "${args[@]}"
    dir="$dir/bench-$build"
    local baseline
    baseline=$(wc -c < "$dir/release/examples/size_baseline")
    for program in "${programs[@]:1}"; do
        local size
        size=$(wc -c < "$dir/release/examples/$program")
        printf '| %s | %s | %d | %d |\n' "$name" "$program" "$size" "$((size - baseline))"
    done
}

echo "| Settings | Program | Stripped binary (bytes) | Over an empty program (bytes) |"
echo "|---|---|---|---|"
measure default autotools CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
measure size homebrew CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_PROFILE_RELEASE_LTO=fat \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_PROFILE_RELEASE_PANIC=abort
