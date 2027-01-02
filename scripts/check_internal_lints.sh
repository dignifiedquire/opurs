#!/usr/bin/env bash
# Runs the lints for exported items on the crate-private items of opurs and moggy too.
#
# These lints skip an item that the crate does not export. This script checks a temporary copy in
# which every module, type and `pub(crate)` item is exported. Arguments go to `cargo clippy` for
# opurs.
set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"
copy="$(mktemp -d)"
trap 'rm -rf "$copy"' EXIT

cp -R src moggy Cargo.toml "$copy"
[ ! -f Cargo.lock ] || cp Cargo.lock "$copy"
for entry in README.md benches examples libopus-sys opurs-cli opurs-tools opurs-weights tests; do
  ln -s "$root/$entry" "$copy/$entry"
done
# A `macro_rules` macro cannot be exported this way.
find "$copy/src" "$copy/moggy/src" -name '*.rs' -exec perl -pi -e '
  s/\bpub\((crate|super|in [\w:]+)\) (?!use (fix_const|c_enum|bounded_u8);)/pub /g;
  s/^(\s*)(mod|struct|enum|union) /$1pub $2 /;
' {} +

cd "$copy"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}/internal-lints"
lints=(
  -A warnings
  -D clippy::must_use_candidate
  -D clippy::return_self_not_must_use
  -D missing_copy_implementations
  -D missing_debug_implementations
  -D unnameable_types
)
cargo clippy -p opurs --lib --features dnn,qext,__fixed-point "$@" -- "${lints[@]}"
cargo clippy -p moggy --lib -- "${lints[@]}"
