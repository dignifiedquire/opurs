# Development

**Every change must keep the output bit-exact with the C reference**, for encoders and decoders.

| Folder | Content |
|---|---|
| `src` | The library `opurs` |
| `opurs-weights` | The DNN models of the feature `builtin-weights` |
| `opurs-cli` | The program `opurs` for `.opus` files |
| `opurs-tools` | Tools, benchmarks and the tests that compare opurs with C |
| `opurs-tools/shipped` | The same source as `opurs` without the feature `__internals`, for `codec_time`, `codec_memory` and `shipped_c_parity` |
| `libopus-sys` | libopus as the C reference |
| `moggy` | The library `moggy`, a port of libogg |
| `moggy/tools` | libogg as the C reference, and the tests that compare moggy with C |
| `fuzz` | Fuzz targets, in a workspace of its own |

## Before a commit

```bash
cargo nextest run --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings
./scripts/check_internal_lints.sh
cargo make format                   # `cargo fmt` does not have the options of the project
```

Commit messages start with `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `test:`, `ci:` or `chore:`.

## Test vectors

Run these after a change to the codec:

```bash
cargo make download-vectors
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors --strict-bitexact
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors --strict-bitexact --matrix full
```

With `--features dnn`, it also runs the vectors of the DNN features, which need the models for C from `cargo make download-dnn-data`.

With `--features qext`, the vectors need two runs, because `testvector01` passes only with `--ignore-extensions`, and the QEXT vectors only without it:

```bash
cargo run --release -p opurs-tools --features qext --bin run_vectors2 -- opus_newvectors --strict-bitexact --suite classic --suite multistream --suite projection --ignore-extensions
cargo run --release -p opurs-tools --features qext --bin run_vectors2 -- opus_newvectors --strict-bitexact --suite qext --suite qext-fuzz
```

With the feature `fixed-point`, `libopus-sys` also builds libopus in fixed point, with 24-bit and with 16-bit samples. Its output depends on the width of the CPU, and the second command checks that of 32-bit CPUs:

```bash
cargo nextest run -p opurs-tools --features fixed-point --test "fixed_*"
cargo nextest run -p opurs-tools --features __fixed-point-32-bit --test "fixed_*"
```

On aarch64 Linux, set `CC=clang` for all comparisons with C. gcc evaluates an overflowing sum in the SILK quantizer differently.

## WebAssembly

This runs the tests on `wasm32-wasip1` and `wasm32-unknown-unknown`, except those that expect a panic. It needs Node and both Rust targets:

```bash
./scripts/test_wasm.sh
./scripts/test_wasm.sh --release --features dnn,builtin-weights,qext
./scripts/test_wasm.sh -p moggy
RUSTFLAGS="-C target-feature=+simd128" ./scripts/test_wasm.sh --release
```

`tests/output_digests.rs` holds digests of C's output. If a change of the output is intended, run `cargo nextest run -p opurs-tools --no-default-features --features std --test output_digests_c_parity`, then again with `--features std,qext`, and copy the digests that it prints. It compares the output with C first.

## Finding a difference from C

With this feature, the tests also compare intermediate values of the encoders:

```bash
cargo nextest run -p opurs-tools --cargo-profile=release --features hot-functions
```

The nightly CI run compares `opurs info`, `opurs decode` and `opurs encode` with `opusinfo`, `opusdec` and `opusenc` from opus-tools. The script downloads and builds them in a folder of its own. Resampled output is only compared on x86-64:

```bash
cargo build -p libopus-sys --features simd --target-dir ../opus-tools/libopus
./scripts/build_opus_tools.sh ../opus-tools "$(find ../opus-tools/libopus -name libopus.a)"
OPUS_TOOLS="$PWD/../opus-tools/bin" cargo nextest run -p opurs-cli --cargo-profile=release --run-ignored only
```

Compiler flags turn on debug output, for example `RUSTFLAGS="--cfg opurs_ent_dump"`:

| Flag | Effect |
|---|---|
| `opurs_ent_dump` | Prints the calls of the entropy coder |
| `opurs_osce_dump` | Writes intermediate values of OSCE to files in `/tmp` |
| `opurs_assertions` | Turns on the assertions of upstream, in Rust and in C |

## Performance

```bash
# Time one hot function in Rust and in C, then compare the assembly
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --features hot-functions --bench hot_functions -- pitch_downsample
./scripts/compare_asm.sh pitch_downsample | less

# Encode and decode speech and music, in Rust and in C
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench codec_comparison
```

`shipped_flags.sh` builds libopus with the compiler flags of a shipped build, such as Chromium's. [`opurs-tools/benchmarks`](opurs-tools/benchmarks/README.md) explains how to update the numbers in [BENCHMARKS.md](BENCHMARKS.md).

## Tools

Start them with `cargo run --release -p opurs-tools --bin TOOL -- --help`:

| Tool | Use |
|---|---|
| `opus_demo` | Encodes and decodes raw PCM. `--backend c` uses libopus |
| `opus_multistream_demo` | The same for multistream |
| `opus_compare` | Compares the quality of two PCM files |
| `repacketizer_demo` | Merges and splits packets |
| `dnn_codegen` | Writes the models in `opurs-weights`. Needs `--features dnn` |
| `libm_sweep` | Compares the float functions of `libm` with those of std. Needs `--features libm` |

## Release

An upload to crates.io is final. First check that the nightly CI run of the last commit on `main` is green. Then use [`cargo-release`](https://github.com/crate-ci/cargo-release), which needs [`git-cliff`](https://git-cliff.org):

```bash
cargo release minor             # Shows what would happen
cargo release minor --execute   # Sets the version, updates the changelog, uploads, tags and pushes
```

If the DNN models have changed, release them first, always as a new minor version:

```bash
cargo release minor -p opurs-weights --execute
```

`moggy` and `opurs-cli` have releases of their own. `opurs-cli` needs the other two, so it comes last:

```bash
cargo release minor -p moggy --execute
cargo release minor -p opurs-cli --execute
```

Do not start `cargo release` again after an error, because it would take the next version:

- **The upload failed:** if crates.io does not have the version, remove the release commit with `git reset --hard HEAD~1` and try again.
- **The push failed:** the version is on crates.io. Run `git push --atomic origin main TAG`.
