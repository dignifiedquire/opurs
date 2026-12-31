#!/usr/bin/env bash
# Runs the tests of opurs on WebAssembly with Node, except those that expect a panic. Options are
# those of `cargo test`. `--lib` or `--test` selects the tests, and `-p` another package.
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
case " $* " in
  *" -p "*) ;;
  *) set -- -p opurs --features __internals "$@" ;;
esac
for target in wasm32-wasip1 wasm32-unknown-unknown; do
  runner="['node', '--no-warnings', '$PWD/scripts/wasm_runner.mjs']"
  cargo test --config "target.$target.runner=$runner" \
    --target "$target" "$@"
done
