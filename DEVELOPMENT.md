# Development

## Build

```bash
cargo build
cargo build --release
cargo build -p opurs-tools      # parity harness, CLI tools and C reference (libopus-sys)
```

## Testing

```bash
# Unit and integration tests
cargo nextest run -p opurs

# Release profile
cargo nextest run -p opurs --cargo-profile=release

# Everything, including the C parity tests in opurs-tools
cargo nextest run --workspace --cargo-profile=release

# Intermediate values of the encoders against C
cargo nextest run -p opurs-tools --cargo-profile=release --features hot-functions \
  --test tonality_c_parity --test silk_frame_c_parity
```

### Bit-exact vector tests

These compare Rust encoder/decoder output against the C reference compiled from source in `libopus-sys/`. The suite runs the encoder at 9 bitrates and the decoder at 10 configurations across all IETF test vectors.

```bash
# Download the test vectors
cargo make download-vectors

# Run standard vector tests
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors

# Full matrix (all bitrate/complexity/mode combinations)
cargo run --release -p opurs-tools --bin run_vectors2 -- --matrix full opus_newvectors

# Multistream parity vectors
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors --suite multistream

# Projection parity vectors
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors --suite projection --matrix full --strict-bitexact

# QEXT parity vectors (requires qext feature + qext_vector*.bit assets)
cargo run --release -p opurs-tools --features qext --bin run_vectors2 -- opus_newvectors --suite qext --matrix full --strict-bitexact

# QEXT fuzz parity vectors (requires qext feature + qext_vector*fuzz.bit assets)
cargo run --release -p opurs-tools --features qext --bin run_vectors2 -- opus_newvectors --suite qext-fuzz --matrix full --strict-bitexact

# DRED-Opus parity vectors (requires dnn feature + vector*_opus.bit assets)
cargo run --release -p opurs-tools --features dnn --bin run_vectors2 -- opus_newvectors --suite dred-opus --matrix full

# Dump directory for debugging mismatches
cargo run --release -p opurs-tools --bin run_vectors2 -- opus_newvectors --dump-dir dump/

# Validate Upstream C reference anchors in Rust comments
./scripts/check_upstream_refs.sh

# Compare the vendored libopus with the pinned upstream commit
./scripts/check_vendored_opus.sh
```

CI coverage notes:
- Major platforms (`linux-x86_64`, `macos-arm64`, `windows-x86_64`) run full-matrix suites for `classic`, `multistream`, `projection`, `qext`, `qext-fuzz`, and `dred-opus`; missing suite assets fail CI.
- `linux-x86_64` also checks the 48 kHz output of the classic vectors against their reference audio.
- Non-major platforms run quick classic vectors.
- libFuzzer jobs run the four targets of `fuzz/` for 60s each on push/PR and 600s on daily scheduled CI, with seeds that `scripts/make_fuzz_seeds.py` cuts from the test vectors.

### Test coverage

CI measures which lines of `src/` the tests run, on x86_64 and aarch64, and reports them to [Codecov](https://app.codecov.io/gh/dignifiedquire/opurs). To get the same report as HTML, with the test vectors and the DNN weights in place:

```bash
cargo llvm-cov nextest --workspace --features opurs-tools/dnn,opurs-tools/qext --html
```

Do not add `--release`: an optimized build reports small functions as never run when only the tests call them.

### Builds without std

```bash
# Check the library for a bare-metal target
cargo check -p opurs --lib --no-default-features --features libm,simd --target aarch64-unknown-none

# Compare opurs, with the float functions of the libm crate, with C
cargo nextest run --cargo-profile=release -p opurs-tools --no-default-features --features libm,simd,dred,osce

# Compare the libm crate with std, for every f32 argument. This takes about 6 minutes on 16 cores
cargo run --release -p opurs-tools --features libm --bin libm_sweep
```

`scripts/check_float_symbols.sh` fails in CI when opurs calls a float function that `libm_sweep` does not compare. Then add the expression to the tool, and the function to the script.

### Entropy coder debugging

```bash
cargo test --features ent-dump
```

## Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for detailed results, SIMD dispatch tables, and per-function Rust-vs-C comparisons.

```bash
cargo bench --bench pitch       # Pitch detection (scalar vs SIMD)
cargo bench --bench silk        # SILK inner functions
cargo bench --bench vq          # Vector quantization
cargo bench --bench codec       # End-to-end encode/decode
cargo bench --bench dnn         # DNN inference (requires deep-plc feature)

# Rust against the C reference, in opurs-tools:
cargo bench -p opurs-tools --bench comparison
cargo bench -p opurs-tools --bench codec_comparison # Speech and music end to end, needs the test vectors
cargo bench -p opurs-tools --bench multistream # Multistream encode/decode
cargo bench -p opurs-tools --bench projection  # Projection encode/decode
```

`codec_comparison` encodes and decodes 5 seconds of speech and music from the test vectors, at complexities 5, 9 and 10.

### Optimizing a function

`hot_functions` times the functions that dominate real encodes and decodes, in Rust and in C, on inputs from the test vectors. It first checks that both return the same output. One function takes a few seconds, and the whole file about a minute.

```bash
# 1. Time one function, before and after a change. On Linux, prefix it with `taskset -c 2`
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --features hot-functions --bench hot_functions -- pitch_downsample

# 2. Compare the Rust and C assembly
./scripts/compare_asm.sh pitch_downsample | less

# 3. Count the instructions of a whole encode on Linux, in Rust and in C
./scripts/shipped_flags.sh chromium cargo build --release -p opurs-tools --bin opus_demo
perf stat -e instructions:u target/bench-chromium/release/opus_demo \
  enc audio 48000 2 64000 opus_newvectors/testvector01.dec /dev/null
perf stat -e instructions:u target/bench-chromium/release/opus_demo --backend c \
  enc audio 48000 2 64000 opus_newvectors/testvector01.dec /dev/null
```

`shipped_flags.sh` runs a command that builds libopus with the compiler flags of Chromium, Firefox, a Linux distribution, Homebrew or CMake, and lists them all. Each build has its own target directory.

Instruction counts repeat to about 0.01 percent, so they show changes that a timing hides. When a function is inlined everywhere, the script lists the callers that contain it.

The `hot-functions` feature exports the Rust functions and compiles `libopus-sys/src/hot_functions.c`. It is off in other builds, because exporting a function can stop the compiler from inlining it in the codec. The tests of intermediate values use the same feature.

## CLI Tools

The tools are binaries of `opurs-tools`, which links the C reference (`libopus-sys`).

### opus_demo

Encode and/or decode raw PCM audio.

```bash
# Roundtrip encode + decode
cargo run --release -p opurs-tools --bin opus_demo -- \
  enc-dec audio 48000 2 64000 input.raw output.raw

# Encode only
cargo run --release -p opurs-tools --bin opus_demo -- \
  enc audio 48000 2 128000 input.raw output.opus

# Decode only
cargo run --release -p opurs-tools --bin opus_demo -- \
  dec 48000 2 input.opus output.raw

```

`--backend c` runs the C reference instead of opurs. The options are upstream's as `--` long options, so `-max_payload` is `--max-payload`, and `-16`, `-24` and `-f32` are `--format 16`, `--format 24` and `--format f32`.

### codec_cycles

Code 5 seconds of a test vector with opurs or libopus, for a tool that counts the CPU cycles of the process. The same run with `--passes 0` gives the cycles of the preparation, to subtract.

```bash
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  ./scripts/shipped_flags.sh chromium cargo build --release -p opurs-tools --bin codec_cycles
cd target/bench-chromium/release

# Linux
perf stat -e cycles:u ./codec_cycles opurs encode music64k 10 --vectors ../../../opus_newvectors
perf stat -e cycles:u ./codec_cycles libopus encode music64k 10 --vectors ../../../opus_newvectors

# macOS, with a shared library in place of the libopus built above
/usr/bin/time -l ./codec_cycles libopus --library /opt/homebrew/lib/libopus.dylib \
  encode music64k 10 --vectors ../../../opus_newvectors
```

### opus_multistream_demo

Encode and/or decode multichannel raw PCM audio through the multistream API.

```bash
# Roundtrip (3 channels, 2 streams, 1 coupled)
cargo run --release -p opurs-tools --bin opus_multistream_demo -- \
  enc-dec audio 48000 3 2 1 96000 input.raw output.raw
```

### opus_compare

Compare two raw audio files using a PEAQ-style quality metric.

```bash
cargo run --release -p opurs-tools --bin opus_compare -- reference.raw degraded.raw
```

### repacketizer_demo

Merge or split Opus packets.

```bash
cargo run --release -p opurs-tools --bin repacketizer_demo -- input.opus output.opus
```

### multistream_demo

Minimal in-memory multistream encode/decode example of the `opurs` crate.

```bash
cargo run --release --example multistream_demo
```

## Correctness

**Every change must maintain bit-exact output with the C reference.**

- **Decoder**: decoded samples must be identical to C at all 5 sample rates (8/12/16/24/48 kHz), mono and stereo
- **Encoder**: encoded bitstreams must be byte-for-byte identical to C at all 9 test bitrates (10k--240k bps)
- Run `cargo nextest run --workspace` after any change. Run vector tests for changes touching codec internals

## Commit Conventions

Prefixes: `test:`, `refactor:`, `fix:`, `perf:`, `chore:`, `docs:`

Pre-commit checks:

```bash
cargo build
cargo nextest run --workspace
cargo clippy --workspace --all-targets -- -D warnings
./scripts/check_internal_lints.sh
cargo make format-check
```

`scripts/check_internal_lints.sh` runs the lints for exported items on the crate-private ones too: `Debug`, `Copy` and `must_use`.

`cargo make format` formats the workspace and the fuzz crate with the project's rustfmt options. Plain `cargo fmt` does not apply them.
