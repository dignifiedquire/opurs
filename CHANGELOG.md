# Changelog

All notable changes to opurs will be documented in this file.

<!-- git-cliff: end of header -->
## 0.1.0 - 2026-12-29

The first release on crates.io. opurs encodes and decodes audio in the Opus format. It is
written in Rust and needs no C compiler.

opurs is a port of libopus, the reference implementation of Opus. For the same input, settings
and CPU, it returns the same packets and samples as a float build of the upstream commit
`02ba31e1` of 2026-12-12, which is newer than libopus 1.6.1. [PARITY.md](PARITY.md) lists the
changes since 1.6.1, how the two are compared, and the few exceptions.

### Codec

- `Encoder` and `Decoder` for mono and stereo at 8 to 48 kHz, with packets of 2.5 to 120 ms.
  Samples are 16-bit or 24-bit integers or floats.
- Concealment of lost packets, forward error correction to recover them, and almost no data
  during silence (DTX).
- `multistream` for up to 255 channels, such as surround sound, and `projection` for Ambisonics.
- `packet` for parsing, merging, splitting and padding packets, and `custom` for Opus Custom,
  a variant for closed systems with its own frame sizes.
- SIMD code for x86, x86_64 and aarch64, selected at run time.

### Cargo features

`simd` and `std` are on by default. All others are off:

- `qext`: the quality extension (Opus HD), with sample rates up to 96 kHz.
- `deep-plc`: neural concealment of lost packets.
- `dred`: redundant data that recovers long losses.
- `osce`: neural enhancement of speech, and bandwidth extension.
- `dnn`: the three neural features together. `builtin-weights` compiles their models into the
  program, and `set_dnn_blob` loads them without it.
- `libm`: builds without std. They need a global allocator.
- `nightly`: NEON code on 32-bit ARM, with a nightly compiler.

### Limits

- opurs codes Opus packets. It does not read or write files such as Ogg Opus or WebM.
- It computes in floating point. libopus also has a fixed-point version, and opurs does not.
- The packet format of `qext` changed after libopus 1.6.1, so the encoder and the decoder of a
  stream need the same one. Decoders without the extension ignore its data.
- `custom` has only the predefined modes of libopus.

### Platforms

- **Compared with libopus in CI:** Linux on x86_64, aarch64, i686 and ARMv7, macOS on aarch64 and
  x86_64, and Windows on x86_64 and i686.
- **Compiled in CI:** Android, iOS, Windows on aarch64, Linux on riscv64, WebAssembly, and bare
  metal on Cortex-M, aarch64 and RISC-V.
- **Rust:** 1.89 or newer.
