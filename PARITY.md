# Parity with libopus

opurs aims to match libopus 1.6.1 exactly: identical encoder bytes and decoder
samples for every public API path, feature and SIMD tier. This file records what
is ported, how each part is compared with the C reference, and what is not
compared yet.

## Reference

The C reference is libopus 1.6.1, vendored in `libopus-sys/opus` and built by
`libopus-sys`:

- float build, without `FIXED_POINT` or `FLOAT_APPROX`
- `-ffp-contract=off` and a strict floating-point model (`/fp:strict` on MSVC)
- runtime CPU detection, `ENABLE_HARDENING` and `ENABLE_OPUS_CUSTOM_API`
- `ENABLE_QEXT` with the `qext` feature
- deep PLC, DRED and OSCE (including BWE) with the `tools-dnn` feature

## Legend

- `[x]` ported, `[ ]` not ported
- **lockstep**: a proptest harness drives opurs and C with the same random
  operations and compares every return code, output byte or sample, and getter,
  at every C arch level the machine can run (`tests/*_c_parity.rs`)
- **vectors**: the IETF and xiph test vectors through `run_vectors2`, bit-exact
- **unit**: targeted tests against C or ports of upstream's own tests
- **none**: not compared with C

## Features

- [x] Decoder (`OpusDecoder`): SILK, CELT and hybrid, 8 to 48 kHz, i16, i24 and
  f32 output, gain, complexity, phase inversion, extensions and reset.
  **lockstep**, **vectors**
  - [x] Classic packet loss concealment. **lockstep**
  - [x] In-band FEC (LBRR). **lockstep**
  - [x] Deep PLC, SILK and CELT neural concealment. **lockstep** (`tools-dnn`)
  - [x] DRED parse, process and decode. **lockstep** (`tools-dnn`)
  - [x] OSCE LACE and NoLACE. **lockstep** (`tools-dnn`)
  - [x] OSCE bandwidth extension. **lockstep**, **unit** (`tests/osce_bwe_features.rs`)
  - [x] 96 kHz output and QEXT payloads (`qext`), including damaged
    payloads. **lockstep**, **vectors**
  - [x] Built-in DNN weights, loaded at creation as upstream does
    (`builtin-weights`), and weight blobs (`set_dnn_blob`). **unit**
- [x] Encoder (`OpusEncoder`): all five applications, every control, 8 to
  48 kHz input (96 kHz with `qext`), i16, i24 and f32 input, 2.5 to 120 ms
  frames, CBR, VBR, CVBR, DTX and FEC. **lockstep**, **vectors**
  - [x] DRED encoding. **lockstep** (`tools-dnn`)
  - [x] QEXT encoding (`OPUS_SET_QEXT`), including the multistream and
    custom encoders. **lockstep**
- [x] Multistream encoder and decoder, mapping families 1 (surround),
  2 (ambisonics) and 255. **lockstep**, **vectors**
- [x] Projection encoder and decoder (ambisonics with mixing matrices, mapping
  family 3). **lockstep**, **vectors**
- [x] Packet parsing, padding, repacketizer and extensions. **lockstep**
  (`tests/packet_c_parity.rs`)
- [x] Custom API (`OpusCustomEncoder`, `OpusCustomDecoder`) for the static
  modes. **lockstep** (`tests/custom_c_parity.rs`)
  - [ ] Custom controls without an opurs setter: start and end band,
    prediction, stream channels, phase inversion, input clipping, LFE, and the
    getters
  - [ ] `CUSTOM_MODES` (arbitrary sample rates and frame sizes); the C
    reference is built without it
- [ ] Fixed-point build (`FIXED_POINT`)
- [ ] `FLOAT_APPROX` build

## SIMD tiers

The harnesses cap both sides to the same C arch level, so every tier is
compared on one machine.

| Architecture | C arch levels | Compared |
|---|---|---|
| x86, x86_64 | 0 scalar, 1 SSE, 2 SSE2, 3 SSE4.1, 4 AVX2 | lockstep at every level |
| aarch64 | 3 NEON, 4 DOTPROD | lockstep at 3 and 4; the C build presumes NEON, so levels 0 to 2 are not comparable |
| i686 | 0 to 4 | vectors in CI, with the C reference built by clang; no lockstep runs. A gcc-built reference compiles scalar tails to x87 and diverges (fix pending) |

## Where the comparisons run

| Where | What |
|---|---|
| CI, every pull request | lockstep harnesses with `tools-dnn` and `qext` on Linux x86_64, macOS arm64 and Windows x86_64, 256 cases each; vectors on Linux x86_64, macOS arm64 and Windows x86_64 (classic with and without `qext`, multistream, projection, qext, qext-fuzz, dred-opus); quick vectors on i686 Linux and Windows; the four fuzzers (`fuzz/`) with `dnn` and `qext` for 60 s each on Linux x86_64 |
| CI, main and nightly | the above, plus Intel macOS and the macOS DNN jobs; nightly, the fuzzers run 10 min each |
| Before each merge, by hand | lockstep harnesses at 3,000 to 10,000 cases on aarch64, on x86 levels 0 to 3 under Rosetta, and on a Linux AVX2 host for level 4, with and without `qext` and `tools-dnn` |

## Not compared yet

- Deep lockstep runs (thousands of cases instead of 256) happen by hand
  before merges, not in CI.
- aarch64 C arch levels 0 to 2, lockstep runs on i686, and a gcc-built i686
  C reference.
- Upstream tests not yet ported: the float math tests (`test_atan2`,
  `testdiv`, `test_cos`, `testcelt_float2int16`,
  `testopus_limit2_checkwithin1`).

## Upstream behavior kept for exactness

opurs reproduces these upstream behaviors so that its output stays identical:

- The projection encoder's 24-bit entry point analyzes its input through
  `downmix_int`, which reads 32-bit samples as 16-bit halves.
- The NEON delayed-decision quantizer sums two harmonic shaping taps with
  `silk_ADD32`; the overflow is evaluated in 64 bits, as optimized C builds do.
- Where upstream's 32-bit arithmetic overflows (for example the CBR budget at
  96 kHz), opurs wraps, as optimized C builds do.
- On crafted QEXT payloads, upstream's decoder uses a band of its output as
  scratch space, so dual stereo overwrites that band; opurs reproduces this.
- When the budget leaves no room for CELT, the reported final range keeps
  CELT's previous value, as upstream's does.
