#!/usr/bin/env bash
# Checks what the arithmetic parameter of the codecs costs the programs of `binary_size.sh`.
#
# Usage: ./scripts/check_program_size.sh [BASE]
#
# A program may be at most 1 percent larger than with opurs at the revision BASE, by default the
# last commit of `origin/main` in this branch. The crate of a program has about 2 kB of code and may
# have at most 4 kB. Parts of the codecs that are compiled in it exceed that, because opurs has to
# compile all of them, with its own optimization level.
set -euo pipefail

cd "$(dirname "$0")/.."
base=$(git rev-parse --verify "${1:-$(git merge-base HEAD origin/main)}^{commit}")
target="${CARGO_TARGET_DIR:-$PWD/target}/program-size"
failed=0

rm -rf "$target"
mkdir -p "$target/source"
git archive "$base" | tar -x -C "$target/source"

echo "Sizes at $base:"
CARGO_TARGET_DIR="$target/base" "$target/source/scripts/binary_size.sh" opurs | tee "$target/base.md"
echo "Sizes of this tree:"
CARGO_TARGET_DIR="$target/tree" ./scripts/binary_size.sh opurs | tee "$target/tree.md"

rows=$(grep size_opurs "$target/tree.md")
while IFS='| ' read -r _ settings program size _; do
    before=$(awk -F' *[|] *' -v key="$settings $program" '$2 " " $3 == key { print $4 }' \
        "$target/base.md")
    : "${before:?no size of $program with the settings $settings at $base}"
    if [ "$((size * 100))" -gt "$((before * 101))" ]; then
        echo "error: $program with the settings $settings grew from $before to $size bytes." >&2
        failed=1
    fi
done <<< "$rows"

CARGO_TARGET_DIR="$target/tree/object" cargo rustc -q --release \
    --manifest-path "$target/tree/binary-size/Cargo.toml" --bin size_opurs -- \
    --emit="obj=$target/size_opurs.o" -C codegen-units=1
if [ "$(uname -s)" = Darwin ]; then
    code=$(size -m "$target/size_opurs.o" | awk '/__TEXT, __text/ { sum += $NF } END { print sum }')
else
    code=$(size -A "$target/size_opurs.o" | awk '/^\.text/ { sum += $2 } END { print sum }')
fi
echo "Code in the crate of size_opurs: $code bytes"
if [ "${code:?no code in the object file}" -gt 4000 ]; then
    echo "error: The crate of size_opurs compiles parts of the codecs itself." >&2
    failed=1
fi
exit "$failed"
