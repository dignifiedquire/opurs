#!/usr/bin/env bash
# Runs the tests of opurs on WebAssembly with Node. Options are those of `cargo test`.
#
# The two targets have different math libraries, that of wasi-libc and that of Rust. On
# wasm32-unknown-unknown a failed test prints only a stack trace, because the target has no output.
set -euo pipefail

cd "$(dirname "$0")/.."
export CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings $PWD/scripts/wasm_runner.mjs"
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER="$CARGO_TARGET_WASM32_WASIP1_RUNNER"
for target in wasm32-wasip1 wasm32-unknown-unknown; do
  cargo test -p opurs --target "$target" --lib --tests --features __internals "$@"
done
