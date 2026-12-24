# Benchmarks

These measurements compare opurs with the C builds of libopus that people
actually ship. They were taken on December 22 and 23, 2026, at commit `65f7fdd4`.

## C builds people ship

| Build | Arithmetic | Compiler and flags | `FLOAT_APPROX` | Output equals opurs |
|---|---|---|---|---|
| Chromium (also WebRTC and Electron) | float | clang `-O3`, `-ffp-contract=off` (all of Chromium's clang builds) | no | yes, on x86_64 and aarch64 |
| Firefox | float on every platform | clang, `-O3` on macOS and in Linux PGO builds, `-O2` otherwise, default contraction | no | on x86_64. On aarch64 clang fuses multiply-adds, and 159 of 1,473 strict vectors match |
| Debian, Ubuntu | float, fixed-point on arm, armel, mips and mipsel | autotools, gcc `-O2` | yes (the autotools default on x86, ARM, aarch64, POWER and ia64) | no, 899 of 1,416 classic vectors match |
| Fedora | float, fixed-point on arm, aarch64 and ppc64 | autotools, gcc `-O2` | yes | no |
| Arch | float | Meson, gcc `-O2`, assembly disabled | no (the Meson default) | yes |
| Homebrew | float | autotools, clang `-Os` (Homebrew's compiler wrapper) | yes | no |
| Android platform | fixed-point, 16-bit internal resolution | clang `-O2`, NEON on ARM | not applicable | no |
| CMake `Release` builds | float | `-O3` | no (the CMake default) | on x86_64. On aarch64 compilers fuse multiply-adds by default, as for Firefox |

opurs reproduces float libopus without `FLOAT_APPROX` and without fused
multiply-adds, which is what Meson, CMake and Chromium build. `FLOAT_APPROX`
replaces `celt_log2` and `celt_exp2` with polynomial approximations, which
changes the output but not the speed (within 1 percent on both x86 hosts).
Debian, Fedora and Arch also enable custom modes, and Debian and Arch the DNN
features. Custom modes switch off a faster de-emphasis in C's stereo decoder, so
decoding stereo music takes 5 to 7 percent longer. The other builds leave them
out.

## Method

- `codec_comparison` encodes and decodes 5 seconds of 48 kHz audio in 20 ms
  frames: speech from the IETF test vector 6 and music from vector 1. Encoding runs
  at complexity 5 and 10. Complexity 9, libopus's default, takes as long as 10 in
  opurs and in the float builds.
- Both sides use their default runtime SIMD dispatch, and C selects its highest
  level on every machine (AVX2 on both x86 hosts, NEON with DOTPROD on the M4).
  Neither side is built with `target-cpu`.
- Each C build lives in its own target directory and is selected through
  environment variables of `libopus-sys`: `OPUS_SYS_STOCK_FLAGS=1` drops the
  parity build's strict floating-point flags and uses `-O2`, `CFLAGS` adds flags
  (a later `-O` wins), `CC` picks the compiler, `OPUS_SYS_NO_CUSTOM_MODES=1`
  leaves out custom modes, and `OPUS_SYS_FIXED_POINT=1` builds upstream's
  fixed-point library. The Debian and Arch builds here have custom modes, the
  others do not, as shipped.
- Every build is timed in three separate processes, and each process times Rust and
  C one after the other. The builds take turns. The Linux hosts run them on one
  pinned core of an otherwise idle machine, and the Mac with the other workloads
  paused, starting below a load of 4.
- A time is the median of the processes' Criterion medians. The Rust column covers
  the processes of all builds, and each table states how far those times spread.
- A ratio is the median over the three processes of Rust's time divided by C's, so
  below 1 opurs is faster. Dividing the rounded times can give a result that differs
  by 0.01.
- A program can run slower for as long as its file stays in memory, depending on the
  memory pages it lands in. On the EPYC, opurs decoded music 10 percent slower in one
  such file, with many more instruction cache misses. Every process therefore uses a
  fresh copy of the program.

## Speed

### x86_64: AMD EPYC 7302P, rustc 1.100.1, gcc 14.2, clang 19.1

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Encode | voice, 12 kbps mono | 5 | 24.16 ms | 30.81 ms | 30.85 ms | 34.49 ms | 34.47 ms | 32.61 ms | 39.03 ms | 0.78x | 0.70x |
| Encode | voice, 12 kbps mono | 10 | 30.91 ms | 46.19 ms | 46.22 ms | 51.53 ms | 51.54 ms | 49.49 ms | 57.77 ms | 0.67x | 0.60x |
| Encode | voice, 32 kbps mono | 5 | 29.11 ms | 37.06 ms | 37.07 ms | 41.36 ms | 41.33 ms | 39.05 ms | 50.10 ms | 0.78x | 0.70x |
| Encode | voice, 32 kbps mono | 10 | 36.16 ms | 53.18 ms | 53.12 ms | 58.84 ms | 58.85 ms | 56.41 ms | 69.61 ms | 0.68x | 0.61x |
| Encode | music, 64 kbps stereo | 5 | 14.61 ms | 20.29 ms | 20.26 ms | 25.70 ms | 25.69 ms | 24.32 ms | 40.01 ms | 0.72x | 0.57x |
| Encode | music, 64 kbps stereo | 10 | 21.46 ms | 27.85 ms | 27.99 ms | 34.05 ms | 34.05 ms | 31.88 ms | 50.40 ms | 0.77x | 0.63x |
| Encode | music, 128 kbps stereo | 5 | 17.86 ms | 24.07 ms | 24.05 ms | 29.61 ms | 29.56 ms | 28.17 ms | 46.79 ms | 0.74x | 0.60x |
| Encode | music, 128 kbps stereo | 10 | 28.60 ms | 35.84 ms | 36.12 ms | 43.27 ms | 43.23 ms | 40.67 ms | 65.80 ms | 0.80x | 0.66x |
| Decode | voice, 12 kbps mono | - | 3.29 ms | 4.40 ms | 4.39 ms | 5.10 ms | 5.10 ms | 4.89 ms | 4.33 ms | 0.75x | 0.64x |
| Decode | voice, 32 kbps mono | - | 6.33 ms | 7.96 ms | 7.98 ms | 9.20 ms | 9.19 ms | 8.55 ms | 10.20 ms | 0.79x | 0.69x |
| Decode | music, 64 kbps stereo | - | 6.68 ms | 8.48 ms | 8.46 ms | 10.90 ms | 10.86 ms | 9.71 ms | 13.35 ms | 0.79x | 0.61x |
| Decode | music, 128 kbps stereo | - | 9.87 ms | 12.08 ms | 12.12 ms | 14.91 ms | 14.90 ms | 13.45 ms | 17.75 ms | 0.82x | 0.66x |

Rust's measurements spread by up to 3.5 percent, C's by up to 1.4 percent.

### x86_64: Intel Xeon Platinum 8358P, rustc 1.100.0, gcc 14.2, clang 19.1

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Encode | voice, 12 kbps mono | 5 | 23.41 ms | 30.47 ms | 30.44 ms | 33.93 ms | 33.93 ms | 31.96 ms | 35.40 ms | 0.77x | 0.69x |
| Encode | voice, 12 kbps mono | 10 | 31.10 ms | 46.65 ms | 46.56 ms | 48.25 ms | 48.32 ms | 44.95 ms | 50.17 ms | 0.69x | 0.64x |
| Encode | voice, 32 kbps mono | 5 | 28.55 ms | 37.61 ms | 37.60 ms | 41.65 ms | 41.75 ms | 39.68 ms | 45.27 ms | 0.76x | 0.69x |
| Encode | voice, 32 kbps mono | 10 | 36.37 ms | 54.32 ms | 54.19 ms | 56.28 ms | 56.42 ms | 52.95 ms | 60.49 ms | 0.69x | 0.65x |
| Encode | music, 64 kbps stereo | 5 | 15.15 ms | 22.76 ms | 22.73 ms | 27.41 ms | 27.48 ms | 26.93 ms | 34.73 ms | 0.66x | 0.55x |
| Encode | music, 64 kbps stereo | 10 | 21.74 ms | 29.83 ms | 29.91 ms | 35.40 ms | 35.51 ms | 34.37 ms | 44.38 ms | 0.72x | 0.61x |
| Encode | music, 128 kbps stereo | 5 | 18.36 ms | 26.44 ms | 26.42 ms | 31.36 ms | 31.47 ms | 30.86 ms | 40.86 ms | 0.70x | 0.59x |
| Encode | music, 128 kbps stereo | 10 | 28.91 ms | 37.92 ms | 38.04 ms | 44.69 ms | 44.80 ms | 43.55 ms | 58.91 ms | 0.76x | 0.65x |
| Decode | voice, 12 kbps mono | - | 2.97 ms | 3.64 ms | 3.65 ms | 4.40 ms | 4.40 ms | 4.14 ms | 3.64 ms | 0.82x | 0.67x |
| Decode | voice, 32 kbps mono | - | 6.10 ms | 7.17 ms | 7.17 ms | 8.51 ms | 8.48 ms | 7.88 ms | 9.01 ms | 0.85x | 0.71x |
| Decode | music, 64 kbps stereo | - | 6.45 ms | 7.86 ms | 7.88 ms | 10.27 ms | 10.21 ms | 9.20 ms | 11.67 ms | 0.83x | 0.63x |
| Decode | music, 128 kbps stereo | - | 9.41 ms | 11.08 ms | 11.11 ms | 13.93 ms | 13.83 ms | 12.81 ms | 15.68 ms | 0.86x | 0.67x |

Rust's measurements spread by up to 4.5 percent, C's by up to 1.2 percent.

### aarch64: Apple M4 Max, rustc 1.100.0

The Chromium, Firefox and Android builds use LLVM's clang 23.1.7, the Homebrew
build Apple clang 21.

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Homebrew | Android (fixed-point) | Rust / Chromium | Rust / Firefox | Rust / Homebrew |
|---|---|---|---|---|---|---|---|---|---|---|
@@M4 rows@@

Only the Chromium build produces Rust's output on aarch64. Rust's measurements
spread by up to @@M4 spread@@ percent on this laptop, so differences of a few percent between
columns are noise.

### Summary

- Against the fastest C build with the same output, opurs takes 67 to 82 percent of
  C's time on the EPYC, 66 to 86 percent on the Xeon and @@M4 Chromium range@@ on the
  M4.
- Decoding stereo music at 128 kbps is the closest case. @@M4 and Firefox@@
- Against the builds Debian and Fedora ship, opurs takes 55 to 71 percent of the
  time, and against Homebrew's @@M4 Homebrew range@@ percent.
- clang builds of libopus are faster than gcc builds. A clang build is the fastest C
  build in 22 of the 24 x86_64 cases.
- Upstream's fixed-point build is 4 to 58 percent slower than the gcc `-O2` float
  build on x86_64, except for decoding 12 kbps voice, where it is 15 to 17 percent
  faster. On the M4, against the Chromium build, it is @@M4 fixed-point@@.

## Memory

### State size

The same on aarch64 and x86_64, for the encoder and decoder of the Opus API:

| Codec | opurs struct | opurs heap | opurs total | C float | C fixed-point |
|---|---|---|---|---|---|
| Encoder, mono | 49,120 B | 35,720 B | 84,840 B | 31,668 B | 29,276 B |
| Encoder, stereo | 49,120 B | 52,296 B | 101,416 B | 48,684 B | 43,900 B |
| Decoder, mono | 9,904 B | 22,792 B | 32,696 B | 18,468 B | 18,404 B |
| Decoder, stereo | 9,904 B | 31,464 B | 41,368 B | 27,236 B | 27,124 B |

The heap holds the codec's history and its scratch buffers. C keeps its scratch on
the stack. An opurs encoder also has room for a second SILK channel and for a 96 kHz
stereo delay buffer in every configuration, where C allocates them for the channel
count and the build.

### Per call

Measured with `codec_memory` over 50 frames of 20 ms. The stack is the most
either side used in one call. C allocates no heap memory after creating a codec.
The opurs Opus encoder and decoder allocate only on the first call at a larger
frame size, where they grow their scratch to that size and keep it.

| Operation | Configuration | opurs stack (aarch64) | C stack (aarch64) | opurs stack (x86_64) | C stack (x86_64) | opurs heap |
|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 30,240 B | 59,440 B | 30,176 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 128 kbps stereo | 30,240 B | 59,440 B | 30,176 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 16 kbps mono VoIP | 65,936 B | 40,640 B | 55,232 B | 40,256 B | 2 allocations on the first frame, 8,448 B kept |
| Encode | 64 kbps mono VoIP | 30,240 B | 33,312 B | 30,176 B | 33,120 B | 2 allocations on the first frame, 8,448 B kept |
| Decode | 64 kbps stereo | 19,024 B | 24,912 B | 18,944 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 128 kbps stereo | 19,024 B | 24,944 B | 18,944 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 16 kbps mono VoIP | 19,160 B | 13,976 B | 19,184 B | 14,288 B | 1 allocation on the first frame, 3,840 B kept |
| Decode | 64 kbps mono VoIP | 19,024 B | 14,496 B | 18,944 B | 14,496 B | 1 allocation on the first frame, 3,840 B kept |

## Binary size

`scripts/binary_size.sh` builds minimal programs that encode and decode one
frame, strips them, and subtracts an empty program. "Release defaults" is
Cargo's `release` profile with C at `-O2`. "Size-optimized" is `opt-level = "s"`,
fat LTO, one codegen unit and `panic = "abort"`, with C at `-Os`. All programs are
built with rustc 1.100.0. macOS pads each segment of a program to 16 KB, so the
aarch64 sizes change in steps of about that size.

| Program | aarch64, release defaults | aarch64, size-optimized | x86_64, release defaults | x86_64, size-optimized |
|---|---|---|---|---|
| opurs, encode and decode | 712,944 B | 397,200 B | 907,576 B | 517,344 B |
| libopus, encode and decode | 371,936 B | 272,640 B | 363,648 B | 277,672 B |
| opurs, decode only | 249,104 B | 182,112 B | 340,904 B | 222,880 B |
| libopus, decode only | 153,360 B | 120,288 B | 151,688 B | 120,192 B |

## SIMD Implementations

### x86/x86_64
- **SSE**: xcorr_kernel, celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, comb_filter_const
- **SSE2**: silk_inner_product_FLP (fallback), silk_vad_energy, op_pvq_search
- **SSE4.1**: silk_noise_shape_quantizer_short_prediction, silk_NSQ (full quantizer), silk_NSQ_del_dec (quantizer + scale_states), silk_VQ_WMat_EC
- **AVX2**: xcorr_kernel (8-wide), celt_pitch_xcorr (8 correlations/iter), silk_NSQ_del_dec (full quantizer, 4-state parallel)
- **AVX2+FMA**: silk_inner_product_FLP (4-wide f64 with fused multiply-add)

### aarch64
- **NEON**: xcorr_kernel, celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, silk_noise_shape_quantizer_short_prediction, silk_inner_product_FLP, silk_NSQ_noise_shape_feedback_loop, silk_LPC_inverse_pred_gain, silk_NSQ_del_dec (full quantizer, 4-state parallel)

### Dispatch Hierarchy (x86/x86_64)

```
celt_pitch_xcorr:  AVX2 > SSE > scalar
xcorr_kernel:      SSE > scalar
celt_inner_prod:   SSE > scalar
dual_inner_prod:   SSE > scalar
comb_filter_const: SSE > scalar
silk_inner_FLP:    AVX2+FMA > SSE2 > scalar
silk_short_pred:   SSE4.1 > scalar
silk_NSQ:          SSE4.1 > scalar
silk_NSQ_del_dec:  AVX2 > SSE4.1 > scalar
silk_VQ_WMat_EC:   SSE4.1 > scalar
silk_vad_energy:   SSE2 > scalar
op_pvq_search:     SSE2 > scalar
```

### Dispatch Hierarchy (aarch64)

```
celt_pitch_xcorr:          NEON > scalar
xcorr_kernel:              NEON > scalar
celt_inner_prod:           NEON > scalar
dual_inner_prod:           NEON > scalar
silk_inner_FLP:            NEON > scalar
silk_short_pred:           NEON > scalar
silk_feedback_loop:        NEON > scalar
silk_LPC_inv_pred_gain:    NEON > scalar
silk_NSQ_del_dec:          NEON > scalar
```

## Running Benchmarks

```bash
# Rust only: functions (scalar against SIMD dispatch) and the end-to-end codec
cargo bench --bench pitch
cargo bench --bench silk
cargo bench --bench vq
cargo bench --bench dnn
cargo bench --bench codec
cargo bench --features "dnn,builtin-weights" --bench dnn_codec

# Rust against C, functions and end to end, against the strict parity build
cargo bench -p opurs-tools --bench comparison
cargo bench -p opurs-tools --bench codec_comparison
cargo bench -p opurs-tools --features dnn --bench dnn_comparison
cargo bench -p opurs-tools --bench multistream
cargo bench -p opurs-tools --bench projection

# codec_comparison against the shipped builds, each in its own target directory
CC=clang OPUS_SYS_STOCK_FLAGS=1 OPUS_SYS_NO_CUSTOM_MODES=1 CFLAGS="-O3 -ffp-contract=off" CARGO_TARGET_DIR=target/bench-chromium \
  cargo bench -p opurs-tools --bench codec_comparison
CC=clang OPUS_SYS_STOCK_FLAGS=1 OPUS_SYS_NO_CUSTOM_MODES=1 CFLAGS=-O3 CARGO_TARGET_DIR=target/bench-firefox \
  cargo bench -p opurs-tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 CFLAGS=-DFLOAT_APPROX CARGO_TARGET_DIR=target/bench-debian \
  cargo bench -p opurs-tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 CARGO_TARGET_DIR=target/bench-arch \
  cargo bench -p opurs-tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 OPUS_SYS_NO_CUSTOM_MODES=1 CFLAGS=-O3 CARGO_TARGET_DIR=target/bench-cmake \
  cargo bench -p opurs-tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 OPUS_SYS_NO_CUSTOM_MODES=1 CFLAGS="-Os -DFLOAT_APPROX" CARGO_TARGET_DIR=target/bench-homebrew \
  cargo bench -p opurs-tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 OPUS_SYS_NO_CUSTOM_MODES=1 OPUS_SYS_FIXED_POINT=1 CARGO_TARGET_DIR=target/bench-fixed \
  cargo bench -p opurs-tools --bench codec_comparison

# Memory and binary size
cargo run --release -p opurs-tools --bin codec_memory
./scripts/binary_size.sh

# Summaries of the multistream and projection Criterion output
./scripts/criterion_multistream_summary.sh target/criterion target/criterion/multistream-summary.md
./scripts/criterion_projection_summary.sh target/criterion target/criterion/projection-summary.md
```

On Linux the default `cc` is gcc. On macOS it is Apple clang, which fuses
multiply-adds unless `-ffp-contract=off` is given.

## Notes

- SIMD paths can differ from scalar in accumulation order, as libopus's do. opurs
  matches the C reference at each SIMD level. See [PARITY.md](PARITY.md).
- aarch64 NEON is always available. DOTPROD and the x86 features are detected at
  runtime with the `cpufeatures` crate.
- `--no-default-features` disables all SIMD, falling through to scalar.
- C SIMD is compiled when the `simd` feature of `opurs-tools` is active, as it is
  by default. The feature switches `opurs/simd` and `libopus-sys/simd` together.
- The bench profile uses `lto = "thin"` and `codegen-units = 1`.
- The C reference on aarch64 has no NEON variant of `silk_inner_product_FLP`, which
  opurs provides.
