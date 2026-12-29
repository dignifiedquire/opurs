# opurs

[![CI](https://github.com/dignifiedquire/opurs/actions/workflows/ci.yml/badge.svg)](https://github.com/dignifiedquire/opurs/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/dignifiedquire/opurs/branch/main/graph/badge.svg)](https://app.codecov.io/gh/dignifiedquire/opurs)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89+-blue.svg)](https://www.rust-lang.org)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

> A bit exact Rust implementation of libopus.

`opurs` is a full port of libopus, the reference implementation of Opus to Rust, with the goal of covering all use cases and features.

The Opus codec itself is designed for interactive speech and audio transmission over the Internet. It is designed by the IETF Codec Working Group and incorporates technology from Skype's SILK codec and Xiph.Org's CELT codec.

## Usage

```bash
cargo add opurs
```

### Example

```rust
use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};

fn main() -> opurs::Result<()> {
    let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)?;
    encoder.set_bitrate(Bitrate::try_from(96_000)?);
    let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo)?;

    // A 20 ms frame of interleaved stereo at 48 kHz.
    let pcm = vec![0i16; 2 * 960];
    let mut packet = [0u8; 1500];
    let len = encoder.encode(&pcm, &mut packet)?;

    let mut out = vec![0i16; 2 * 960];
    let samples = decoder.decode(Input::Packet(&packet[..len]), &mut out)?;
    assert_eq!(samples, 960);

    // A lost packet is concealed for the duration of `out`.
    decoder.decode(Input::Lost, &mut out)?;
    Ok(())
}
```

More examples are in the [`examples/`](examples) directory.

### Build settings

#### Development

Without optimization, as in the default dev profile, opurs takes tens of times as
long. So it is recommend to add this to your `Cargo.toml`.

```toml
[profile.dev.package.opurs]
opt-level = 3
```

#### Release

To improve performance in the final build setting `codegen-units = 1` is recommended.


## Migrating from libopus

Most calls of the crates `opus`, `opus2` and `audiopus` have a direct counterpart.
These differ more:

| `opus`, `opus2` and `audiopus` | opurs |
|---|---|
| Sample rate as a number | `SampleRate::Hz48000`, or `SampleRate::try_from(48_000)?` |
| `Bitrate::Bits(64_000)` | `Bitrate::try_from(64_000)?` |
| `Application::LowDelay` | `Application::RestrictedLowDelay` |
| `Bandwidth::Auto`, `Signal::Auto` | `None` |
| `set_vbr(true)`, the default | `set_rate_control(RateControl::ConstrainedVbr)`, also the default |
| `set_vbr_constraint(false)` | `set_rate_control(RateControl::Vbr)` |
| `set_vbr(false)` | `set_rate_control(RateControl::Cbr)` |
| `set_inband_fec(true)` | `set_inband_fec(InbandFec::Enabled)` |
| `set_packet_loss_perc(10)` | `set_packet_loss(PacketLoss::try_from(10)?)` |
| `encode_vec(&pcm, 4000)?` | `encode(&pcm, &mut packet)?`, which returns the length of the packet |
| `decode(packet, &mut pcm, false)?` | `decode(Input::Packet(packet), &mut pcm)?` |
| `decode(&[], &mut pcm, false)?`, with `None` in `audiopus` | `decode(Input::Lost, &mut pcm)?` |
| `decode(next, &mut pcm, true)?` | `decode(Input::Fec(next), &mut pcm)?` |
| `decoder.get_nb_samples(packet)?` | `packet::count_samples(packet, decoder.sample_rate())?` |
| `reset_state()?` | `reset()` |
| `SoftClip::new(Channels::Stereo)` | `packet::SoftClip::new(2)` |

`set_vbr(true)` is **not** `RateControl::Vbr`. In libopus it keeps the constraint
on the bitrate, which is on by default. An empty packet returns an error in
opurs, and only `Input::Lost` conceals a loss.

## Features

| Feature | Default | Effect |
|---|---|---|
| `simd` | yes | SIMD kernels: SSE to AVX2 on x86 and x86_64, NEON and DOTPROD on aarch64 |
| `nightly` | no | NEON kernels on 32-bit ARM from ARMv7 on, for nightly compilers. Has no effect on other targets |
| `std` | yes | Uses std. Without it, opurs needs an allocator and the feature `libm` |
| `libm` | no | Uses the float functions of the `libm` crate, unless `std` is on |
| `qext` | no | The quality extension (Opus HD): 96 kHz audio, extra CELT bands and precision |
| `deep-plc` | no | Neural packet loss concealment, at decoder complexity 5 and above |
| `dred` | no | DRED encoding, and the `dred` module to decode it. Enables `deep-plc` |
| `osce` | no | LACE and NoLACE speech enhancement at decoder complexity 6 and above, and bandwidth extension |
| `dnn` | no | Enables `deep-plc`, `dred` and `osce` |
| `builtin-weights` | no | Compiles the models of the enabled DNN features into the binary and loads them at creation. Without it, `set_dnn_blob` loads them. Enables `std` |
| `assertions` | no | Upstream's internal assertions |
| `ent-dump` | no | Prints entropy coder calls, for tracing a divergence from C |
| `osce-dump-debug` | no | Writes OSCE intermediates to files, for debugging |
| `internals` | no | Hidden hooks for the parity tools, without stability guarantees |

Without `simd`, opurs runs the scalar code and matches libopus at its scalar
level. The DNN features are the exception on x86_64 and aarch64: C always uses
its SSE2 or NEON kernels for them, so their output can differ in the last bits.

## `no_std` builds

`opurs` builds can build without std, and then needs the `libm` feature to provide the necessary mathetmatical functions.

```bash
cargo add opurs --no-default-features --features libm
```

The packets and samples stay those of a build with std.
[PARITY.md](PARITY.md#builds-without-std) lists the systems where this was
checked.

## MSRV

Rust 1.89.

## Parity and performance

- [PARITY.md](PARITY.md) lists what is ported, how each part is compared with libopus, and what is not compared yet.
- [BENCHMARKS.md](BENCHMARKS.md) compares speed, memory and binary size with the libopus builds commonly ship.
- [DEVELOPMENT.md](DEVELOPMENT.md) covers building, testing and tooling.

## Credits

libopus is the work of the [Xiph.Org Foundation](https://opus-codec.org/) and
the other authors listed in the [LICENSE](LICENSE). opurs started as
[DCNick3's](https://github.com/DCNick3/unsafe-libopus)
[c2rust](https://github.com/immunant/c2rust) translation of libopus.

## License

BSD 3-Clause, as libopus. See [LICENSE](LICENSE).
