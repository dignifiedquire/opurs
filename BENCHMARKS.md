# Benchmarks

These measurements compare opurs with the C builds of libopus that people
actually ship. They were taken on December 22, 2026, at commit `6e5f30f2`. A later
change makes encoding stereo music another 2 to 5 percent faster, which the tables
do not include.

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
  C one after the other. The builds take turns on the Linux hosts, on one pinned core
  of an otherwise idle machine. The Mac runs with the other workloads paused,
  starting below a load of 4.
- A time is the median of the processes' Criterion medians. The Rust column covers
  the processes of all builds, and each table states how far those times spread.
- A ratio is the median over the three processes of Rust's time divided by C's, so
  below 1 opurs is faster. Dividing the rounded times can give a result that differs
  by 0.01.
- A program can run slower for as long as its file stays in memory, depending on the
  memory pages it lands in. On the EPYC, opurs decoded music 10 percent slower in one
  such file, with many more instruction cache misses. That build was measured again.
  The repeated run, and every process on the Xeon, uses a fresh copy of the program.

## Speed

### x86_64: AMD EPYC 7302P, rustc 1.100.1, gcc 14.2, clang 19.1

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Encode | voice, 12 kbps mono | 5 | 24.16 ms | 30.87 ms | 30.92 ms | 34.58 ms | 34.57 ms | 32.62 ms | 38.89 ms | 0.78x | 0.70x |
| Encode | voice, 12 kbps mono | 10 | 30.92 ms | 45.91 ms | 45.91 ms | 51.50 ms | 51.48 ms | 49.52 ms | 57.72 ms | 0.67x | 0.60x |
| Encode | voice, 32 kbps mono | 5 | 29.15 ms | 37.10 ms | 37.20 ms | 41.40 ms | 41.41 ms | 39.13 ms | 50.01 ms | 0.79x | 0.70x |
| Encode | voice, 32 kbps mono | 10 | 36.22 ms | 52.85 ms | 52.84 ms | 58.79 ms | 58.84 ms | 56.46 ms | 69.61 ms | 0.69x | 0.62x |
| Encode | music, 64 kbps stereo | 5 | 15.21 ms | 20.28 ms | 20.34 ms | 25.67 ms | 25.63 ms | 24.33 ms | 39.98 ms | 0.75x | 0.59x |
| Encode | music, 64 kbps stereo | 10 | 22.16 ms | 27.89 ms | 28.07 ms | 34.03 ms | 33.97 ms | 31.94 ms | 50.31 ms | 0.80x | 0.65x |
| Encode | music, 128 kbps stereo | 5 | 18.89 ms | 24.03 ms | 24.10 ms | 29.59 ms | 29.48 ms | 28.21 ms | 46.69 ms | 0.79x | 0.64x |
| Encode | music, 128 kbps stereo | 10 | 29.97 ms | 35.85 ms | 36.19 ms | 43.28 ms | 43.10 ms | 40.75 ms | 65.70 ms | 0.84x | 0.69x |
| Decode | voice, 12 kbps mono | - | 3.46 ms | 4.43 ms | 4.44 ms | 5.11 ms | 5.11 ms | 4.89 ms | 4.33 ms | 0.79x | 0.68x |
| Decode | voice, 32 kbps mono | - | 6.55 ms | 8.00 ms | 7.99 ms | 9.19 ms | 9.19 ms | 8.54 ms | 10.22 ms | 0.83x | 0.71x |
| Decode | music, 64 kbps stereo | - | 7.54 ms | 8.49 ms | 8.46 ms | 10.87 ms | 10.87 ms | 9.77 ms | 13.37 ms | 0.89x | 0.70x |
| Decode | music, 128 kbps stereo | - | 11.26 ms | 12.10 ms | 12.07 ms | 14.88 ms | 14.90 ms | 13.54 ms | 17.76 ms | 0.93x | 0.76x |

Rust's measurements spread by up to 2.0 percent, C's by up to 1.3 percent.

### x86_64: Intel Xeon Platinum 8358P, rustc 1.100.0, gcc 14.2, clang 19.1

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Encode | voice, 12 kbps mono | 5 | 23.40 ms | 30.48 ms | 30.41 ms | 33.89 ms | 33.93 ms | 32.64 ms | 35.40 ms | 0.77x | 0.69x |
| Encode | voice, 12 kbps mono | 10 | 31.13 ms | 46.78 ms | 46.25 ms | 48.24 ms | 48.28 ms | 45.21 ms | 50.20 ms | 0.69x | 0.65x |
| Encode | voice, 32 kbps mono | 5 | 28.65 ms | 37.64 ms | 37.60 ms | 41.69 ms | 41.76 ms | 40.20 ms | 45.23 ms | 0.76x | 0.69x |
| Encode | voice, 32 kbps mono | 10 | 36.53 ms | 54.43 ms | 53.80 ms | 56.31 ms | 56.35 ms | 52.93 ms | 60.50 ms | 0.69x | 0.65x |
| Encode | music, 64 kbps stereo | 5 | 15.77 ms | 22.71 ms | 22.81 ms | 27.36 ms | 27.97 ms | 26.93 ms | 34.72 ms | 0.69x | 0.58x |
| Encode | music, 64 kbps stereo | 10 | 22.42 ms | 29.77 ms | 29.95 ms | 35.39 ms | 35.56 ms | 34.46 ms | 44.40 ms | 0.75x | 0.64x |
| Encode | music, 128 kbps stereo | 5 | 19.40 ms | 26.43 ms | 26.51 ms | 31.36 ms | 31.53 ms | 30.89 ms | 40.86 ms | 0.74x | 0.62x |
| Encode | music, 128 kbps stereo | 10 | 30.45 ms | 37.80 ms | 38.14 ms | 44.71 ms | 44.85 ms | 44.20 ms | 59.00 ms | 0.81x | 0.68x |
| Decode | voice, 12 kbps mono | - | 3.09 ms | 3.66 ms | 3.65 ms | 4.39 ms | 4.52 ms | 4.13 ms | 3.64 ms | 0.84x | 0.71x |
| Decode | voice, 32 kbps mono | - | 6.29 ms | 7.19 ms | 7.16 ms | 8.48 ms | 8.50 ms | 7.87 ms | 8.99 ms | 0.87x | 0.75x |
| Decode | music, 64 kbps stereo | - | 7.19 ms | 7.89 ms | 7.88 ms | 10.26 ms | 10.24 ms | 9.22 ms | 11.66 ms | 0.91x | 0.70x |
| Decode | music, 128 kbps stereo | - | 11.08 ms | 11.11 ms | 11.10 ms | 13.91 ms | 13.94 ms | 12.77 ms | 15.71 ms | 1.00x | 0.80x |

Other work loaded this host during the second of the three rounds, and single times
were up to 26 percent slower there. In the other two rounds Rust's measurements
spread by up to 6.0 percent and C's by up to 4.1 percent. Leaving the second round
out changes no ratio by more than 2 percent.

### aarch64: Apple M4 Max, rustc 1.100.0

The Chromium, Firefox and Android builds use LLVM's clang 23.1.7, the Homebrew
build Apple clang 21.

| Operation | Signal | Complexity | Rust | Chromium | Firefox | Homebrew | Android (fixed-point) | Rust / Chromium | Rust / Firefox | Rust / Homebrew |
|---|---|---|---|---|---|---|---|---|---|---|
| Encode | voice, 12 kbps mono | 5 | 11.15 ms | 13.75 ms | 13.31 ms | 15.14 ms | 12.85 ms | 0.80x | 0.84x | 0.75x |
| Encode | voice, 12 kbps mono | 10 | 16.06 ms | 20.86 ms | 20.82 ms | 22.81 ms | 18.96 ms | 0.77x | 0.77x | 0.71x |
| Encode | voice, 32 kbps mono | 5 | 14.09 ms | 17.35 ms | 16.79 ms | 19.00 ms | 16.15 ms | 0.80x | 0.84x | 0.74x |
| Encode | voice, 32 kbps mono | 10 | 18.93 ms | 24.39 ms | 24.25 ms | 26.87 ms | 22.48 ms | 0.77x | 0.78x | 0.71x |
| Encode | music, 64 kbps stereo | 5 | 9.78 ms | 12.13 ms | 11.74 ms | 14.24 ms | 11.64 ms | 0.79x | 0.83x | 0.69x |
| Encode | music, 64 kbps stereo | 10 | 13.48 ms | 16.03 ms | 15.31 ms | 18.72 ms | 16.12 ms | 0.83x | 0.88x | 0.72x |
| Encode | music, 128 kbps stereo | 5 | 12.26 ms | 14.67 ms | 14.24 ms | 16.64 ms | 14.41 ms | 0.83x | 0.86x | 0.74x |
| Encode | music, 128 kbps stereo | 10 | 18.73 ms | 21.24 ms | 20.53 ms | 24.40 ms | 22.26 ms | 0.87x | 0.91x | 0.77x |
| Decode | voice, 12 kbps mono | - | 1.19 ms | 1.55 ms | 1.55 ms | 1.54 ms | 1.54 ms | 0.77x | 0.77x | 0.78x |
| Decode | voice, 32 kbps mono | - | 2.70 ms | 3.16 ms | 3.10 ms | 3.38 ms | 3.61 ms | 0.85x | 0.87x | 0.80x |
| Decode | music, 64 kbps stereo | - | 3.42 ms | 3.41 ms | 3.25 ms | 4.20 ms | 4.62 ms | 0.99x | 1.05x | 0.81x |
| Decode | music, 128 kbps stereo | - | 5.29 ms | 5.15 ms | 4.97 ms | 6.08 ms | 6.58 ms | 1.02x | 1.06x | 0.88x |

Only the Chromium build produces Rust's output on aarch64. Rust's measurements
spread by up to 7.7 percent on this laptop, so differences of a few percent between
columns are noise.

### Summary

- Against the fastest C build with the same output, opurs takes 67 to 93 percent of
  C's time on the EPYC, 69 to 100 percent on the Xeon and 77 to 102 percent on the
  M4.
- Decoding stereo music is the closest case. At 128 kbps opurs is level with C on
  the Xeon and takes 2 percent longer on the M4. Against Firefox's settings it takes
  5 to 6 percent longer there at both music bitrates. They fuse multiply-adds, which
  changes the output.
- Against the builds Debian and Fedora ship, opurs takes 58 to 80 percent of the
  time, and against Homebrew's 69 to 88 percent.
- clang builds of libopus are faster than gcc builds. A clang build is the fastest C
  build in 22 of the 24 x86_64 cases.
- Upstream's fixed-point build is 4 to 58 percent slower than the gcc `-O2` float
  build on x86_64, except for decoding 12 kbps voice, where it is 15 to 17 percent
  faster. On the M4, against the Chromium build, it is 7 to 9 percent faster for
  encoding voice, within 5 percent for encoding music, and 14 to 35 percent slower
  for decoding above 12 kbps.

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
| Encode | 64 kbps stereo | 30,272 B | 59,440 B | 30,208 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 128 kbps stereo | 30,272 B | 59,440 B | 30,208 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 16 kbps mono VoIP | 65,936 B | 40,640 B | 55,232 B | 40,256 B | 2 allocations on the first frame, 8,448 B kept |
| Encode | 64 kbps mono VoIP | 30,272 B | 33,312 B | 30,208 B | 33,120 B | 2 allocations on the first frame, 8,448 B kept |
| Decode | 64 kbps stereo | 18,992 B | 24,912 B | 18,896 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 128 kbps stereo | 18,992 B | 24,944 B | 18,896 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 16 kbps mono VoIP | 19,128 B | 13,976 B | 19,152 B | 14,288 B | 1 allocation on the first frame, 3,840 B kept |
| Decode | 64 kbps mono VoIP | 18,992 B | 14,496 B | 18,896 B | 14,496 B | 1 allocation on the first frame, 3,840 B kept |

## Binary size

`scripts/binary_size.sh` builds minimal programs that encode and decode one
frame, strips them, and subtracts an empty program. "Release defaults" is
Cargo's `release` profile with C at `-O2`. "Size-optimized" is `opt-level = "s"`,
fat LTO, one codegen unit and `panic = "abort"`, with C at `-Os`.

| Program | aarch64, release defaults | aarch64, size-optimized | x86_64, release defaults | x86_64, size-optimized |
|---|---|---|---|---|
| opurs, encode and decode | 696,400 B | 397,200 B | 887,456 B | 503,712 B |
| libopus, encode and decode | 371,936 B | 272,640 B | 363,296 B | 277,328 B |
| opurs, decode only | 249,088 B | 165,616 B | 324,176 B | 209,568 B |
| libopus, decode only | 153,360 B | 120,288 B | 151,464 B | 120,008 B |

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
