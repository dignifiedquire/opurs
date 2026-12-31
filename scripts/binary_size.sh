#!/usr/bin/env bash
set -euo pipefail

# Prints the stripped sizes of minimal opurs and libopus programs as a Markdown table, for
# Cargo's default release settings with libopus as its autotools build it, at -O2, and for
# size-optimized settings with libopus at -Os.
#
# Usage: ./scripts/binary_size.sh [opurs]
#
# With the argument `opurs`, it measures only the programs of opurs.

cd "$(dirname "$0")/.."
programs=(size_baseline size_opurs size_libopus size_opurs_decoder size_libopus_decoder)
libopus="libopus-sys = { path = \"$PWD/libopus-sys\", features = [\"simd\"] }"
if [ "${1:-}" = opurs ]; then
    programs=(size_baseline size_opurs size_opurs_decoder)
    libopus=
fi

# In the workspace, opurs-tools turns on `__internals`, which makes opurs larger. The programs are
# therefore in a package of their own, with opurs as a user gets it.
package="${CARGO_TARGET_DIR:-$PWD/target}/binary-size"
mkdir -p "$package"
cat > "$package/Cargo.toml" <<END
[workspace]

[package]
name = "binary-size"
edition = "2024"

[dependencies]
opurs = { path = "$PWD" }
$libopus
END
for program in "${programs[@]}"; do
    cat >> "$package/Cargo.toml" <<END

[[bin]]
name = "$program"
path = "$PWD/opurs-tools/examples/$program.rs"
END
done

# Prints the size of a stripped program. On macOS this is the sum of its sections, because the file
# grows in steps of 16 kB.
program_size() {
    if [ "$(uname -s)" = Darwin ]; then
        size -m "$1" | awk '/Section/ { sum += $NF } END { print sum }'
    else
        wc -c < "$1"
    fi
}

# Panics contain the paths of the source files. Relative paths make the sizes independent of the
# folders of this repository and of Cargo, as `OPUS_SYS_STOCK_FLAGS` does for the assertions of
# libopus. Cargo splits RUSTFLAGS at spaces, which a path can contain, so the flags go into
# CARGO_ENCODED_RUSTFLAGS, separated by 0x1f. If both are set, Cargo ignores RUSTFLAGS.
if [ -n "${CARGO_ENCODED_RUSTFLAGS+set}" ]; then
    rustflags=$CARGO_ENCODED_RUSTFLAGS
else
    read -ra words <<< "${RUSTFLAGS:-}"
    rustflags=$(IFS=$'\x1f' && echo "${words[*]-}")
fi
rustflags+="${rustflags:+$'\x1f'}--remap-path-prefix=$PWD/="
rustflags+=$'\x1f'"--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}/registry/src/="

measure() {
    local name=$1
    shift
    local dir="${CARGO_TARGET_DIR:-target}/binary-size-$name"
    env "$@" CARGO_TARGET_DIR="$dir" CARGO_PROFILE_RELEASE_DEBUG=false \
        CARGO_PROFILE_RELEASE_STRIP=true CARGO_ENCODED_RUSTFLAGS="$rustflags" \
        ./scripts/shipped_flags.sh autotools \
        cargo build -q --release --manifest-path "$package/Cargo.toml"
    dir="$dir/bench-autotools"
    local baseline
    baseline=$(program_size "$dir/release/size_baseline")
    for program in "${programs[@]:1}"; do
        local size
        size=$(program_size "$dir/release/$program")
        printf '| %s | %s | %d | %d |\n' "$name" "$program" "$size" "$((size - baseline))"
    done
}

echo "| Settings | Program | Stripped program (bytes) | Over an empty program (bytes) |"
echo "|---|---|---|---|"
measure default CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
measure size CFLAGS=-Os CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_PROFILE_RELEASE_LTO=fat \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_PROFILE_RELEASE_PANIC=abort
