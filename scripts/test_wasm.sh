#!/usr/bin/env bash
# Runs the tests of opurs on WebAssembly with Node, except those that expect a panic. Options are
# those of `cargo test`, and `--lib` or `--test` selects the tests.
#
# The two targets have different math libraries, that of wasi-libc and that of Rust. On
# wasm32-unknown-unknown a failed test prints only a stack trace, because the target has no output.
set -euo pipefail

cd "$(dirname "$0")/.."
node --version
case " $* " in
  *" --lib "* | *" --test "*) ;;
  *) set -- --lib --tests "$@" ;;
esac
for target in wasm32-wasip1 wasm32-unknown-unknown; do
  runner="['node', '--no-warnings', '$PWD/scripts/wasm_runner.mjs']"
  cargo test --config "target.$target.runner=$runner" \
    -p opurs --target "$target" --features __internals "$@"
done
