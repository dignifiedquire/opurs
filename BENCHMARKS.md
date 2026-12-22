# Benchmarks

These measurements compare opurs with the C builds of libopus that people
actually ship, on December 21 and 22, 2026.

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

- `codec_comparison` encodes and decodes 1 second of 48 kHz audio in 20 ms
  frames at complexity 10. Each time is a Criterion median (2 s warm-up, 8 s
  measurement). The tables below were measured with the earlier two-tone signal
  at complexity 10, and `codec_comparison` now uses speech and music, so its
  numbers do not compare with them.
- Both sides use their default runtime SIMD dispatch, and C selects its highest
  level on every machine (AVX2 on both x86 hosts, NEON with DOTPROD on the M4).
  Neither side is built with `target-cpu`.
- Every C build in the tables below had custom modes on. For Chromium, Firefox,
  CMake, Homebrew and Android this is wrong: on the Xeon, the shipped Chromium
  configuration decodes stereo music 5 percent (128 kbps) to 7 percent (64 kbps)
  faster than measured here. Encoding and mono decoding do not change.
- Each C build lives in its own target directory and is selected through
  environment variables of `libopus-sys`: `OPUS_SYS_STOCK_FLAGS=1` drops the
  parity build's strict floating-point flags and uses `-O2`, `CFLAGS` adds flags
  (a later `-O` wins), `CC` picks the compiler, `OPUS_SYS_NO_CUSTOM_MODES=1`
  leaves out custom modes, and `OPUS_SYS_FIXED_POINT=1` builds upstream's
  fixed-point library.
- The Linux hosts run one pinned core (`taskset -c 2`) on an otherwise idle
  machine. The Mac runs with the other workloads paused, starting below a load
  of 4.
- The Rust column is the median of the Rust measurements taken alongside each C
  build. Each table states how far those measurements spread.
- The ratio columns divide Rust's time by the fastest C build with Rust's output,
  and by the build most users of that platform get from their package manager.

## Speed

### x86_64: AMD EPYC 7302P, rustc 1.100.1, gcc 14.2, clang 19.1

| Operation | Configuration | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 7.05 ms | 6.16 ms | 6.14 ms | 7.17 ms | 7.16 ms | 6.74 ms | 10.56 ms | 1.15x | 0.98x |
| Encode | 128 kbps stereo | 8.85 ms | 7.93 ms | 7.93 ms | 8.98 ms | 8.95 ms | 8.45 ms | 13.55 ms | 1.12x | 0.99x |
| Encode | 16 kbps mono VoIP | 11.74 ms | 11.19 ms | 11.34 ms | 12.37 ms | 12.36 ms | 11.77 ms | 14.40 ms | 1.05x | 0.95x |
| Encode | 64 kbps mono VoIP | 4.47 ms | 4.04 ms | 4.05 ms | 4.67 ms | 4.67 ms | 4.45 ms | 6.82 ms | 1.11x | 0.96x |
| Decode | 64 kbps stereo | 2.02 ms | 1.89 ms | 1.87 ms | 2.24 ms | 2.23 ms | 2.02 ms | 2.92 ms | 1.08x | 0.90x |
| Decode | 128 kbps stereo | 2.61 ms | 2.44 ms | 2.42 ms | 2.77 ms | 2.78 ms | 2.54 ms | 3.51 ms | 1.08x | 0.94x |

Rust's measurements spread by up to 4.5 percent.

### x86_64: Intel Xeon Platinum 8358P, rustc 1.100.0, gcc 14.2, clang 19.1

| Operation | Configuration | Rust | Chromium | Firefox | Debian, Fedora | Arch | CMake | Fixed-point | Rust / fastest C with Rust's output | Rust / Debian, Fedora |
|---|---|---|---|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 7.07 ms | 6.40 ms | 6.39 ms | 7.51 ms | 7.53 ms | 7.28 ms | 9.36 ms | 1.11x | 0.94x |
| Encode | 128 kbps stereo | 8.93 ms | 8.16 ms | 8.14 ms | 9.25 ms | 9.27 ms | 9.01 ms | 12.03 ms | 1.10x | 0.96x |
| Encode | 16 kbps mono VoIP | 11.93 ms | 11.42 ms | 11.33 ms | 11.72 ms | 11.73 ms | 10.87 ms | 12.36 ms | 1.10x | 1.02x |
| Encode | 64 kbps mono VoIP | 4.64 ms | 4.44 ms | 4.32 ms | 4.92 ms | 4.94 ms | 4.83 ms | 6.03 ms | 1.07x | 0.94x |
| Decode | 64 kbps stereo | 1.90 ms | 1.73 ms | 1.73 ms | 2.07 ms | 2.05 ms | 1.87 ms | 2.53 ms | 1.10x | 0.92x |
| Decode | 128 kbps stereo | 2.46 ms | 2.21 ms | 2.21 ms | 2.57 ms | 2.55 ms | 2.34 ms | 3.06 ms | 1.12x | 0.96x |

Rust's measurements spread by up to 4.8 percent.

### aarch64: Apple M4 Max, rustc 1.100.0, Apple clang 21

| Operation | Configuration | Rust | Chromium | Firefox | Homebrew | Android (fixed-point) | Rust / fastest C with Rust's output | Rust / Homebrew |
|---|---|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 3.58 ms | 3.01 ms | 3.01 ms | 3.50 ms | 3.08 ms | 1.19x | 1.02x |
| Encode | 128 kbps stereo | 4.58 ms | 3.87 ms | 3.77 ms | 4.53 ms | 4.65 ms | 1.18x | 1.01x |
| Encode | 16 kbps mono VoIP | 5.21 ms | 5.53 ms | 5.17 ms | 5.75 ms | 4.93 ms | 0.94x | 0.91x |
| Encode | 64 kbps mono VoIP | 2.49 ms | 2.17 ms | 2.10 ms | 2.67 ms | 2.15 ms | 1.15x | 0.93x |
| Decode | 64 kbps stereo | 0.82 ms | 0.80 ms | 0.78 ms | 0.83 ms | 1.05 ms | 1.02x | 0.98x |
| Decode | 128 kbps stereo | 1.01 ms | 0.95 ms | 0.94 ms | 1.00 ms | 1.14 ms | 1.06x | 1.01x |

Only the Chromium build produces Rust's output on aarch64. Rust's measurements
spread by up to 12.0 percent on this laptop, so differences below that are
noise.

### Summary

- Against the fastest C build with the same output, opurs is 5 to 15 percent
  slower on x86_64. On aarch64 it is 15 to 19 percent slower for CELT encoding,
  2 to 6 percent slower for decoding, and 6 percent faster for 16 kbps SILK
  encoding.
- Against the builds Debian and Fedora ship (gcc `-O2`), opurs is faster in 11
  of the 12 x86_64 cases. Against Homebrew's `-Os` build it is within 2 percent,
  except for mono VoIP encoding, where opurs is 7 to 9 percent faster.
- clang builds of libopus are noticeably faster than gcc builds. The fastest C
  build is one of the clang builds Chromium and Firefox use in 11 of the 12
  x86_64 cases.
- Upstream's fixed-point build is 5 to 51 percent slower than the gcc `-O2`
  float build on x86_64. On aarch64, against the Chromium build, it is 19 to 31
  percent slower for decoding, up to 20 percent slower for CELT encoding, and 11
  percent faster for 16 kbps SILK encoding.

## Memory

### State size

The same on all three machines, for the encoder and decoder of the Opus API:

| Codec | opurs struct | opurs heap | opurs total | C float | C fixed-point |
|---|---|---|---|---|---|
| Encoder, mono | 57,288 B | 11,828 B | 69,116 B | 31,668 B | 29,276 B |
| Encoder, stereo | 57,288 B | 12,308 B | 69,596 B | 48,684 B | 43,900 B |
| Decoder, mono | 44,568 B | 8,288 B | 52,856 B | 18,468 B | 18,404 B |
| Decoder, stereo | 44,568 B | 8,288 B | 52,856 B | 27,236 B | 27,124 B |

opurs sizes every state for stereo and for the QEXT extension's 96 kHz buffers,
where C sizes them for the channel count and the build. The heap holds scratch
buffers allocated with the codec, which C keeps on the stack.

### Per call

Measured with `codec_memory` over 50 frames of 20 ms. The stack is the most
either side used in one call. C allocates no heap memory after creating a codec.
The opurs Opus encoder and decoder allocate only on the first call at a larger
frame size, where they grow their scratch to that size and keep it.

| Operation | Configuration | opurs stack (aarch64) | C stack (aarch64) | opurs stack (x86_64) | C stack (x86_64) | opurs heap |
|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 104,096 B | 59,440 B | 106,512 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 128 kbps stereo | 104,112 B | 59,440 B | 106,544 B | 60,048 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 16 kbps mono VoIP | 103,120 B | 40,640 B | 105,632 B | 40,256 B | 2 allocations on the first frame, 8,448 B kept |
| Encode | 64 kbps mono VoIP | 103,760 B | 33,312 B | 106,224 B | 33,120 B | 2 allocations on the first frame, 8,448 B kept |
| Decode | 64 kbps stereo | 60,976 B | 24,912 B | 63,344 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 128 kbps stereo | 60,992 B | 24,944 B | 63,408 B | 24,976 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 16 kbps mono VoIP | 60,000 B | 13,976 B | 62,496 B | 14,288 B | 1 allocation on the first frame, 3,840 B kept |
| Decode | 64 kbps mono VoIP | 60,640 B | 14,496 B | 63,056 B | 14,496 B | 1 allocation on the first frame, 3,840 B kept |

## Binary size

`scripts/binary_size.sh` builds minimal programs that encode and decode one
frame, strips them, and subtracts an empty program. "Release defaults" is
Cargo's `release` profile with C at `-O2`. "Size-optimized" is `opt-level = "s"`,
fat LTO, one codegen unit and `panic = "abort"`, with C at `-Os`.

| Program | aarch64, release defaults | aarch64, size-optimized | x86_64, release defaults | x86_64, size-optimized |
|---|---|---|---|---|
| opurs, encode and decode | 696,384 B | 380,672 B | 849,192 B | 504,040 B |
| libopus, encode and decode | 371,936 B | 272,640 B | 363,136 B | 277,160 B |
| opurs, decode only | 249,104 B | 165,600 B | 315,720 B | 213,624 B |
| libopus, decode only | 153,360 B | 120,288 B | 151,432 B | 119,968 B |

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
