# Benchmarks

The end-to-end comparison below was measured on December 20, 2026. The sections
after it are older; see [Older measurements](#older-measurements).

## Method

- `codec_comparison` encodes and decodes 1 second of 48 kHz audio in 20 ms
  frames at complexity 10. Each time is a Criterion median.
- Both sides use their default runtime SIMD dispatch, and C selects its highest
  level on both machines (DOTPROD on the M4, AVX2 on the Xeon). Neither side is
  built with `target-cpu`.
- The C library is built five ways:
  - **Reference**: the parity build, at `-O3` with strict floating point
    (`-ffp-contract=off`, plus `-ffp-model=strict` with clang).
  - **Autotools and Meson default**: `-O2` (autoconf's default, and Meson's
    `debugoptimized`), via `OPUS_SYS_STOCK_FLAGS=1`.
  - **CMake default**: `-O3` (CMake's `Release`), via `OPUS_SYS_STOCK_FLAGS=1
    CFLAGS=-O3`.
  - Both defaults again with `-ffp-contract=off` added.
- On aarch64, clang fuses multiply-adds by default, so the two default builds
  change the output (114 of 1,416 classic vectors match); only the reference and
  the `-ffp-contract=off` builds produce Rust's output (all 1,473 strict vectors).
  On x86_64, gcc does not fuse in these modes, and every build produces Rust's
  output (all 1,473 strict vectors for `-O2` and `-O3`).
- The ratio columns divide Rust's time by the fastest C build of each kind. The
  Rust column is the median over the five runs.
- Upstream's optional `FLOAT_APPROX` and `OPUS_FAST_MATH` builds are faster but
  off by default and change the output, so they are not measured.

## End-to-End Codec: Rust vs C

### aarch64: Apple M4 Max, Apple clang 21, rustc 1.100

| Operation | Configuration | Rust | C reference (`-O3`, strict) | C autotools and Meson (`-O2`) | C CMake (`-O3`) | Rust / fastest C with Rust's output | Rust / fastest C |
|---|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 3.70 ms | 3.41 ms | 2.99 ms | 3.02 ms | 1.27x | 1.27x |
| Encode | 128 kbps stereo | 4.56 ms | 4.38 ms | 3.84 ms | 4.03 ms | 1.19x | 1.19x |
| Encode | 16 kbps mono VoIP | 5.19 ms | 5.76 ms | 5.13 ms | 5.57 ms | 1.01x | 1.01x |
| Encode | 64 kbps mono VoIP | 2.41 ms | 2.48 ms | 2.14 ms | 2.47 ms | 1.14x | 1.14x |
| Decode | 64 kbps stereo | 809 us | 799 us | 772 us | 808 us | 1.03x | 1.05x |
| Decode | 128 kbps stereo | 1.00 ms | 956 us | 926 us | 1.02 ms | 1.06x | 1.08x |

Run-to-run variation on this laptop is up to 5 percent, so differences of that
size between C builds are noise.

### x86_64: Intel Xeon Platinum 8358P, Debian gcc 14, rustc 1.99, one pinned core

| Operation | Configuration | Rust | C reference (`-O3`, strict) | C autotools and Meson (`-O2`) | C CMake (`-O3`) | Rust / fastest C with Rust's output | Rust / fastest C |
|---|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 7.48 ms | 7.28 ms | 7.50 ms | 7.61 ms | 1.03x | 1.03x |
| Encode | 128 kbps stereo | 9.33 ms | 9.03 ms | 9.29 ms | 9.45 ms | 1.03x | 1.03x |
| Encode | 16 kbps mono VoIP | 11.95 ms | 10.96 ms | 11.74 ms | 10.87 ms | 1.10x | 1.10x |
| Encode | 64 kbps mono VoIP | 4.63 ms | 4.84 ms | 4.94 ms | 4.83 ms | 0.96x | 0.96x |
| Decode | 64 kbps stereo | 1.85 ms | 1.87 ms | 2.05 ms | 1.87 ms | 0.99x | 0.99x |
| Decode | 128 kbps stereo | 2.40 ms | 2.34 ms | 2.54 ms | 2.34 ms | 1.03x | 1.03x |

On x86_64, Rust is within 3 percent of the fastest C build on decode and CELT
encode, faster on 64 kbps mono encode, and 10 percent slower on 16 kbps SILK
encode. On aarch64, against the fastest C build with the same output, it is 3 to
6 percent slower on decode, 14 to 27 percent slower on CELT encode, and level on
16 kbps SILK encode. Upstream's default floating-point model lets clang optimize
loops across the encoder that the strict reference build does not.

## Older measurements

The sections below are from February 26, 2026, on an Apple M4 with rustc 1.93.1
and `RUSTFLAGS="-C target-cpu=native"` for Rust only, against the strict
reference build. They predate many parity and performance changes and are kept
for history.

## End-to-End Codec: Rust-only

### aarch64 (latest rerun)

Rust encode/decode throughput without C comparison. 48 kHz, 20 ms frames, complexity 10,
50 frames (1 second), rerun on this arm64 machine.

| Operation | Configuration | Time |
|-----------|--------------|------|
| Encode | 32 kbps stereo | 3.58 ms |
| Encode | 64 kbps stereo | 4.31 ms |
| Encode | 128 kbps stereo | 5.64 ms |
| Encode | 16 kbps mono VOIP | 5.97 ms |
| Encode | 32 kbps mono VOIP | 2.59 ms |
| Encode | 64 kbps mono VOIP | 3.12 ms |
| Decode | 32 kbps stereo | 989 us |
| Decode | 64 kbps stereo | 996 us |
| Decode | 128 kbps stereo | 1.21 ms |

### x86_64 Linux (historical run kept)

Rust encode/decode throughput without C comparison. 48 kHz, 20 ms frames, complexity 10,
50 frames (1 second).

| Operation | Configuration | Time |
|-----------|--------------|------|
| Encode | 32 kbps stereo | 4.21 ms |
| Encode | 64 kbps stereo | 5.22 ms |
| Encode | 128 kbps stereo | 6.86 ms |
| Encode | 16 kbps mono VOIP | 8.55 ms |
| Encode | 32 kbps mono VOIP | 2.90 ms |
| Encode | 64 kbps mono VOIP | 3.40 ms |
| Decode | 32 kbps stereo | 1.39 ms |
| Decode | 64 kbps stereo | 1.27 ms |
| Decode | 128 kbps stereo | 1.69 ms |

## End-to-End Multistream: Rust vs C (both with SIMD)

Configuration:
- Sample rate: 48 kHz
- Layout matrix:
  - `1ch` => streams=1, coupled=0, mapping `[0]`
  - `2ch` => streams=2, coupled=0, mapping `[0,1]`
  - `6ch` => streams=4, coupled=2, mapping `[0,4,1,2,3,5]` (5.1-style)
- Frame sizes: 10 ms and 20 ms
- Bitrates: 32 kbps, 96 kbps, 192 kbps
- Complexity: 10
- Input: deterministic synthetic signal, 50 frames

### aarch64 (Apple Silicon M4, NEON)

Representative 96 kbps points (median):

| Operation | Scenario | Rust | C (NEON) | Ratio |
|-----------|----------|------|----------|-------|
| Encode | 1ch 10ms | 1.361 ms | 1.114 ms | 1.22x |
| Encode | 1ch 20ms | 2.652 ms | 2.312 ms | 1.15x |
| Encode | 2ch 10ms | 2.139 ms | 1.866 ms | 1.15x |
| Encode | 2ch 20ms | 4.382 ms | 3.953 ms | 1.11x |
| Encode | 6ch 10ms | 13.988 ms | 14.570 ms | **0.96x (Rust faster)** |
| Encode | 6ch 20ms | 17.775 ms | 18.060 ms | **0.98x (Rust faster)** |
| Decode | 1ch 10ms | 0.469 ms | 0.355 ms | 1.32x |
| Decode | 1ch 20ms | 0.951 ms | 0.717 ms | 1.33x |
| Decode | 2ch 10ms | 0.769 ms | 0.569 ms | 1.35x |
| Decode | 2ch 20ms | 1.562 ms | 1.166 ms | 1.34x |
| Decode | 6ch 10ms | 1.820 ms | 1.643 ms | 1.11x |
| Decode | 6ch 20ms | 2.957 ms | 2.587 ms | 1.14x |

Selected low-bitrate (32 kbps) points:

| Operation | Scenario | Rust | C (NEON) | Ratio |
|-----------|----------|------|----------|-------|
| Encode | 2ch 10ms | 5.428 ms | 5.708 ms | **0.95x (Rust faster)** |
| Encode | 2ch 20ms | 6.229 ms | 6.364 ms | **0.98x (Rust faster)** |
| Encode | 6ch 10ms | 6.511 ms | 6.767 ms | **0.96x (Rust faster)** |
| Encode | 6ch 20ms | 16.029 ms | 17.387 ms | **0.92x (Rust faster)** |
| Decode | 2ch 20ms | 1.015 ms | 0.811 ms | 1.25x |
| Decode | 6ch 20ms | 1.392 ms | 1.289 ms | 1.08x |

### x86_64 Linux (AVX2)

Representative 96 kbps points (median):

| Operation | Scenario | Rust | C (SIMD) | Ratio |
|-----------|----------|------|----------|-------|
| Encode | 1ch 10ms | 1.70 ms | 1.36 ms | 1.25x |
| Encode | 1ch 20ms | 3.18 ms | 2.67 ms | 1.19x |
| Encode | 2ch 10ms | 2.88 ms | 2.39 ms | 1.21x |
| Encode | 2ch 20ms | 5.26 ms | 4.57 ms | 1.15x |
| Encode | 6ch 10ms | 21.02 ms | 18.49 ms | 1.14x |
| Encode | 6ch 20ms | 24.14 ms | 21.43 ms | 1.13x |
| Decode | 1ch 10ms | 0.606 ms | 0.462 ms | 1.31x |
| Decode | 1ch 20ms | 1.21 ms | 0.957 ms | 1.27x |
| Decode | 2ch 10ms | 0.937 ms | 0.727 ms | 1.29x |
| Decode | 2ch 20ms | 1.78 ms | 1.39 ms | 1.28x |
| Decode | 6ch 10ms | 2.86 ms | 2.56 ms | 1.12x |
| Decode | 6ch 20ms | 4.26 ms | 3.68 ms | 1.16x |

Selected low-bitrate (32 kbps) points:

| Operation | Scenario | Rust | C (SIMD) | Ratio |
|-----------|----------|------|----------|-------|
| Encode | 1ch 20ms | 2.36 ms | 1.98 ms | 1.19x |
| Encode | 2ch 10ms | 8.27 ms | 7.68 ms | 1.08x |
| Encode | 2ch 20ms | 8.71 ms | 7.94 ms | 1.10x |
| Encode | 6ch 10ms | 9.61 ms | 9.04 ms | 1.06x |
| Encode | 6ch 20ms | 23.05 ms | 22.02 ms | 1.05x |
| Decode | 2ch 20ms | 1.38 ms | 1.15 ms | 1.20x |
| Decode | 6ch 20ms | 2.67 ms | 2.50 ms | 1.07x |

Raw outputs for this update are in `target-local/bench-logs/2026-02-26-arm64/`.

## Projection Benchmark Coverage

Projection benchmark suite (`benches/projection.rs`) now covers:
- End-to-end encode throughput (`projection_encode_cmp`) for Rust vs upstream C
- End-to-end decode throughput (`projection_decode_cmp`) for Rust vs upstream C
- Matrix apply hot path (`projection_matrix_apply`) on Rust demixing path

Run:

```bash
CARGO_TARGET_DIR=target-local RUSTFLAGS="-C target-cpu=native" \
  cargo bench --features tools --bench projection
```

## Per-Function: Rust vs C (with SIMD)

### celt_pitch_xcorr — aarch64 (NEON)

| N | Rust Scalar | C Scalar | Rust NEON | C NEON | Rust vs C NEON |
|---|-------------|----------|-----------|--------|----------------|
| 240x60 | 1.65 us | 2.28 us | 1.95 us | 1.93 us | 1.01x |
| 480x120 | 7.97 us | 9.69 us | 8.79 us | 8.87 us | 0.99x |
| 960x240 | 34.97 us | 39.67 us | 43.89 us | 42.68 us | 1.03x |

Rust NEON is near C NEON at small sizes but slightly slower at 960x240.
Rust scalar remains faster than C scalar in this benchmark.

### celt_pitch_xcorr — x86_64 (AVX2)

| N | Rust Scalar | C Scalar | Rust SIMD | C SIMD | Rust vs C SIMD |
|---|-------------|----------|-----------|--------|----------------|
| 240x60 | 2.32 us | 3.20 us | 444 ns | 430 ns | ~matched |
| 480x120 | 9.38 us | 12.85 us | 1.29 us | 1.30 us | ~matched |
| 960x240 | 37.93 us | 50.71 us | 5.14 us | 5.36 us | **1.04x faster** |

Rust SIMD (AVX2) **matches or slightly beats** C SIMD (AVX2+FMA) for pitch xcorr.
Rust scalar is **25-35% faster** than C scalar due to auto-vectorization differences.

### silk_inner_product_FLP — aarch64 (NEON)

| N | Rust Scalar | C Scalar | Rust NEON | Rust vs C Scalar |
|---|-------------|----------|-----------|------------------|
| 64 | 14.39 ns | 15.83 ns | 14.36 ns | **0.91x (Rust faster)** |
| 240 | 75.91 ns | 59.37 ns | 75.78 ns | 1.28x |
| 480 | 185.39 ns | 118.59 ns | 185.69 ns | 1.57x |
| 960 | 424.10 ns | 236.13 ns | 424.67 ns | 1.80x |

C has no NEON variant for silk_inner_product_FLP on aarch64 (only x86 AVX2).
On this run, Rust dispatch and Rust scalar are nearly identical for this function.

### silk_inner_product_FLP — x86_64 (AVX2)

| N | Rust Scalar | C Scalar | Rust SIMD | C SIMD | Rust vs C SIMD |
|---|-------------|----------|-----------|--------|----------------|
| 64 | 38 ns | 25 ns | 6 ns | 7 ns | **1.1x faster** |
| 240 | 153 ns | 84 ns | 23 ns | 24 ns | ~matched |
| 480 | 313 ns | 167 ns | 49 ns | 49 ns | ~matched |
| 960 | 627 ns | 329 ns | 101 ns | 103 ns | ~matched |

Rust SIMD (AVX2+FMA) **matches** C SIMD (AVX2+FMA) for SILK inner product.

## CELT Pitch Functions — Rust scalar vs NEON dispatch (aarch64)

| Function | N | Scalar | NEON Dispatch | Speedup |
|----------|---|--------|---------------|---------|
| celt_pitch_xcorr | 240x60 | 1.56 us | 1.70 us | 0.92x |
| celt_pitch_xcorr | 480x120 | 7.43 us | 8.38 us | 0.89x |
| celt_pitch_xcorr | 960x240 | 32.35 us | 42.41 us | 0.76x |

On aarch64, NEON dispatch for `celt_pitch_xcorr` is slower than scalar in this run.

## CELT Pitch Functions — Rust scalar vs SIMD dispatch (x86_64)

| Function | N | Scalar | SIMD Dispatch | Speedup |
|----------|---|--------|---------------|---------|
| xcorr_kernel | 64 | 44 ns | 25 ns | 1.8x |
| xcorr_kernel | 240 | 160 ns | 83 ns | 1.9x |
| xcorr_kernel | 480 | 318 ns | 162 ns | 2.0x |
| xcorr_kernel | 960 | 640 ns | 315 ns | 2.0x |
| celt_inner_prod | 64 | 28 ns | 8 ns | 3.3x |
| celt_inner_prod | 240 | 138 ns | 31 ns | 4.4x |
| celt_inner_prod | 480 | 293 ns | 71 ns | 4.1x |
| celt_inner_prod | 960 | 598 ns | 148 ns | 4.0x |
| dual_inner_prod | 64 | 38 ns | 11 ns | 3.6x |
| dual_inner_prod | 240 | 150 ns | 39 ns | 3.8x |
| dual_inner_prod | 480 | 314 ns | 79 ns | 4.0x |
| dual_inner_prod | 960 | 625 ns | 159 ns | 3.9x |
| celt_pitch_xcorr | 240x60 | 2.35 us | 445 ns | 5.3x |
| celt_pitch_xcorr | 480x120 | 9.43 us | 1.30 us | 7.3x |
| celt_pitch_xcorr | 960x240 | 38.5 us | 5.26 us | 7.3x |

## SILK Functions — Rust scalar vs NEON dispatch (aarch64)

| Function | N | Scalar | NEON Dispatch | Speedup |
|----------|---|--------|---------------|---------|
| silk_inner_product_FLP | 64 | 13.88 ns | 13.87 ns | 1.00x |
| silk_inner_product_FLP | 240 | 75.13 ns | 74.71 ns | 1.01x |
| silk_inner_product_FLP | 480 | 185.56 ns | 186.40 ns | ~1.00x |
| silk_inner_product_FLP | 960 | 424.23 ns | 423.71 ns | 1.00x |

## SILK Functions — Rust scalar vs SIMD dispatch (x86_64)

| Function | N | Scalar | SIMD Dispatch | Speedup |
|----------|---|--------|---------------|---------|
| silk_short_prediction | order=10 | 6 ns | 3 ns | 1.8x |
| silk_short_prediction | order=16 | 9 ns | 3 ns | 2.7x |
| silk_inner_product_FLP | 64 | 38 ns | 6 ns | 5.8x |
| silk_inner_product_FLP | 240 | 154 ns | 23 ns | 6.7x |
| silk_inner_product_FLP | 480 | 308 ns | 49 ns | 6.3x |
| silk_inner_product_FLP | 960 | 621 ns | 101 ns | 6.2x |

## DNN Features: Rust vs C (x86_64)

All DNN benchmarks measure 50 frames (1 second) at 48 kHz, mono, with builtin weights
loaded. Both Rust and C use equivalent compiled-in weight data (C auto-loads at init,
Rust loads via `load_dnn_weights()` before the timed region).

### DRED Encoding

Vary bitrate (16k/32k/64k) and DRED duration (8/24/48 frames).
Fixed: VOIP, complexity 10, 10% packet loss.

| Bitrate | DRED Dur | Rust | C | Ratio |
|---------|----------|------|---|-------|
| 16 kbps | 8 | 10.10 ms | 8.38 ms | 1.21x |
| 16 kbps | 24 | 10.29 ms | 8.35 ms | 1.23x |
| 16 kbps | 48 | 10.50 ms | 8.41 ms | 1.25x |
| 32 kbps | 8 | 10.49 ms | 8.61 ms | 1.22x |
| 32 kbps | 24 | 10.54 ms | 8.56 ms | 1.23x |
| 32 kbps | 48 | 10.62 ms | 8.57 ms | 1.24x |
| 64 kbps | 8 | 11.06 ms | 8.78 ms | 1.26x |
| 64 kbps | 24 | 11.00 ms | 9.00 ms | 1.22x |
| 64 kbps | 48 | 10.77 ms | 8.77 ms | 1.23x |

Rust DRED encoding is consistently **21-26% slower** than C across all configurations.
DRED duration has minimal impact on total encode time — the RDOVAE work is roughly constant.
Higher bitrate adds ~0.5 ms due to CELT hybrid mode engagement.

### OSCE Decoding (BBWENet)

Vary bitrate (12k/16k/24k) and complexity (6=LACE, 7=NoLACE, 10=NoLACE).
Fixed: VOIP, OSCE BWE enabled.

| Bitrate | Complexity | OSCE Mode | Rust | C | Ratio |
|---------|-----------|-----------|------|---|-------|
| 12 kbps | 6 (LACE) | LACE | 11.19 ms | 8.68 ms | 1.29x |
| 12 kbps | 7 (NoLACE) | NoLACE | 18.95 ms | 11.08 ms | 1.71x |
| 12 kbps | 10 (NoLACE) | NoLACE | 18.66 ms | 11.11 ms | 1.68x |
| 16 kbps | 6 (LACE) | LACE | 4.78 ms | 2.28 ms | 2.09x |
| 16 kbps | 7 (NoLACE) | NoLACE | 12.18 ms | 4.81 ms | 2.53x |
| 16 kbps | 10 (NoLACE) | NoLACE | 12.08 ms | 4.84 ms | 2.49x |
| 24 kbps | 6 (LACE) | LACE | 4.87 ms | 2.37 ms | 2.06x |
| 24 kbps | 7 (NoLACE) | NoLACE | 12.21 ms | 4.95 ms | 2.47x |
| 24 kbps | 10 (NoLACE) | NoLACE | 12.13 ms | 4.93 ms | 2.46x |

Key observations:
- **LACE** (complexity 6) is ~2x faster than **NoLACE** (complexity 7+) on both sides
- 12 kbps is significantly slower because more frames use SILK-only mode (OSCE active on more frames)
- At 16k/24k, LACE Rust-vs-C gap is **~2x**, NoLACE gap is **~2.5x**
- Complexity 7 vs 10 shows no meaningful difference (both use NoLACE)
- The OSCE neural network inference is the main optimization target

### Deep PLC (Packet Loss Concealment)

Vary complexity (5/7/10) and loss rate (10%/20%/50%).
Fixed: 16 kbps VOIP.

| Complexity | Loss % | Rust | C | Ratio |
|-----------|--------|------|---|-------|
| 5 | 10% | 1.56 ms | 3.82 ms | **0.41x (Rust 2.5x faster)** |
| 5 | 20% | 1.56 ms | 5.02 ms | **0.31x (Rust 3.2x faster)** |
| 5 | 50% | 1.40 ms | 7.40 ms | **0.19x (Rust 5.3x faster)** |
| 7 | 10% | 10.84 ms | 6.78 ms | 1.60x |
| 7 | 20% | 9.88 ms | 7.77 ms | 1.27x |
| 7 | 50% | 6.71 ms | 8.66 ms | **0.78x (Rust faster)** |
| 10 | 10% | 11.00 ms | 6.78 ms | 1.62x |
| 10 | 20% | 9.86 ms | 7.71 ms | 1.28x |
| 10 | 50% | 6.68 ms | 8.63 ms | **0.77x (Rust faster)** |

Key observations:
- **Complexity 5** (PLC-only, no OSCE): Rust is **2.5-5.3x faster** than C across all
  loss rates. The Rust DNN inference for the PLC model compiles very efficiently.
- **Complexity 7+** (OSCE+PLC): Rust is slower at low loss rates (OSCE overhead dominates)
  but catches up and **beats C at 50% loss** where PLC frames dominate.
- C's PLC cost scales linearly with loss rate; Rust's PLC at complexity 5 is nearly
  constant regardless of loss rate (~1.5 ms), suggesting efficient early-exit or
  better branch prediction in the Rust PLC path.
- Complexity 7 vs 10: no meaningful difference (both enable OSCE NoLACE).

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
# Individual function benchmarks (Rust only, scalar vs SIMD dispatch)
cargo bench --bench pitch
cargo bench --bench silk
cargo bench --bench vq
cargo bench --bench dnn

# End-to-end codec benchmarks (Rust only)
cargo bench --bench codec

# DNN codec benchmarks — DRED, OSCE, Deep PLC (Rust only)
cargo bench --features "dnn,builtin-weights" --bench dnn_codec

# Per-function comparison: Rust vs C (scalar + SIMD)
cargo bench --features tools --bench comparison

# End-to-end codec comparison: Rust vs C (with SIMD), against the reference build
cargo bench --features tools --bench codec_comparison

# The same against upstream's default flags, with and without FMA, each in its
# own target directory so the parity builds stay untouched
OPUS_SYS_STOCK_FLAGS=1 CFLAGS=-ffp-contract=off CARGO_TARGET_DIR=target/bench-nofma \
  cargo bench --features tools --bench codec_comparison
OPUS_SYS_STOCK_FLAGS=1 CARGO_TARGET_DIR=target/bench-stock \
  cargo bench --features tools --bench codec_comparison

# DNN comparison: Rust vs C for DRED/OSCE/PLC
cargo bench --features tools-dnn --bench dnn_comparison

# Multistream comparison matrix: Rust vs C
cargo bench --features tools --bench multistream

# Projection comparison matrix + matrix apply
cargo bench --features tools --bench projection

# Summarize Criterion multistream outputs to Markdown
./scripts/criterion_multistream_summary.sh target/criterion target/criterion/multistream-summary.md

# Summarize Criterion projection outputs to Markdown
./scripts/criterion_projection_summary.sh target/criterion target/criterion/projection-summary.md
```

## Notes

- SIMD paths can differ from scalar in accumulation order, as libopus's do. opurs
  matches the C reference at each SIMD level; see [PARITY.md](PARITY.md).
- aarch64 NEON is always available; DOTPROD is detected at runtime.
- x86 features are detected at runtime with `is_x86_feature_detected!`.
- `--no-default-features` disables all SIMD, falling through to scalar.
- C SIMD is automatically compiled when both `tools` and `simd` features are active.
  The `simd` feature forwards to `libopus-sys/simd` via optional dependency forwarding.
- Bench profile uses `lto = "thin"` and `codegen-units = 1` for consistent, optimized results.
- C reference on aarch64 has no NEON variant for `silk_inner_product_FLP` (only x86 has AVX2);
  Rust provides NEON dispatch for this function, giving a consistent advantage on ARM.
