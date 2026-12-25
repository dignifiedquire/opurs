#!/usr/bin/env bash
# Fails when opurs calls a function of the C library that is not listed here, on Linux.
#
# The `libm_sweep` tool compares the float functions in this list with the libm crate. A new one
# needs its expression there first.
set -euo pipefail

cd "$(dirname "$0")/.."
target="${CARGO_TARGET_DIR:-target}/float-symbols"
CARGO_PROFILE_RELEASE_LTO=off CARGO_TARGET_DIR="$target" \
  cargo build --release -p opurs --lib --features dnn,qext,builtin-weights

symbols="$(nm -u "$target/release/libopurs.rlib" 2>/dev/null | awk 'NF == 2 { print $2 }' | sort -u)"
rust='_R.*|_ZN.*|_*rust_.*|_*rustc.*|_Unwind_Resume|__aarch64_ldadd.*'
memory='bcmp|mem(cmp|cpy|move|set)'
exact='(floor|sqrt)f?'
compared='acos|cos|exp|exp2|log|log10|pow|sin'
if ! grep -qx exp <<< "$symbols"; then
  echo "error: found no float functions in the library." >&2
  exit 1
fi
if unknown="$(grep -vxE "$rust|$memory|$exact|$compared" <<< "$symbols")"; then
  echo "error: opurs calls functions that libm_sweep does not compare:" $unknown >&2
  exit 1
fi
echo "opurs calls only float functions that libm_sweep compares."
