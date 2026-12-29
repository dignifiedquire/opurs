# opurs

[![CI](https://github.com/dignifiedquire/opurs/actions/workflows/ci.yml/badge.svg)](https://github.com/dignifiedquire/opurs/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/dignifiedquire/opurs/branch/main/graph/badge.svg)](https://app.codecov.io/gh/dignifiedquire/opurs)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89+-blue.svg)](https://www.rust-lang.org)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

opurs encodes and decodes audio in the Opus format, with the same output as
libopus.

The Opus codec is designed for interactive speech and audio transmission over
the Internet. It is designed by the IETF Codec Working Group and incorporates
technology from Skype's SILK codec and Xiph.Org's CELT codec. Opus is specified
by IETF [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716).

The Opus codec is designed to handle a wide range of interactive audio
applications, including Voice over IP, videoconferencing, in-game chat, and even
remote live music performances. It can scale from low bit-rate narrowband speech
to very high quality stereo music. Its main features are:

- Sampling rates from 8 to 48 kHz
- Bit-rates from 6 kb/s to 510 kb/s
- Support for both constant bit-rate (CBR) and variable bit-rate (VBR)
- Audio bandwidth from narrowband to fullband
- Support for speech and music
- Support for mono and stereo
- Support for multichannel (up to 255 channels)
- Frame sizes from 2.5 ms to 120 ms
- Good loss robustness and packet loss concealment (PLC)
- Floating point implementation

Opus, when coupled with an appropriate container format, is also suitable for
non-realtime stored-file applications such as music distribution, game
soundtracks, portable music players, jukeboxes, and other applications that have
historically used high latency formats such as MP3, AAC, or Vorbis.

Raw Opus bitstreams should be used over RTP according to
[RFC 7587](https://www.rfc-editor.org/rfc/rfc7587). Opus stored in files should
use the Ogg encapsulation for Opus which is described in
[RFC 7845](https://www.rfc-editor.org/rfc/rfc7845).

opurs is a port of libopus, the reference implementation of Opus. It is written
in Rust and needs no C compiler. Any Opus decoder plays its packets, and it
decodes the packets of any Opus encoder. It also has:

- A total delay as low as 5 ms
- In-band forward error correction (FEC) and discontinuous transmission (DTX)
- Layouts for surround sound and Ambisonics
- SIMD code for x86, x86_64 and aarch64, and with a nightly compiler also for
  32-bit ARM, selected at run time
- Optional Cargo features for 96 kHz audio, deep packet loss concealment, deep
  redundancy (DRED) and neural enhancement of speech

## Bit-exactness

Packets and samples equal those of libopus, bit for bit, for the same input,
settings and CPU. Tests compare the two, including the DNN features and the
quality extension.

The tests use a version after libopus 1.6.1. Some of its changes affect the
output, so the packets of opurs can differ from those of 1.6.1.
[`PARITY.md`](PARITY.md) lists the version, the changes and the few exceptions.

The reference is a float build without `FLOAT_APPROX`, as Meson, CMake and
Chromium build libopus, and its compiler fuses no multiply-adds. Debian, Fedora
and Homebrew ship autotools builds with `FLOAT_APPROX`, which changes the output
further.

## Install

```bash
cargo add opurs
```

[CHANGELOG.md](CHANGELOG.md) lists the changes of each version.

Cargo's default release profile is fine. `codegen-units = 1` in the profile of
the final program saves up to 4 percent of the CPU cycles. Avoid `lto = "off"`
with several codegen units, because opurs then takes 1.4 to 3.2 times as long.

Without optimization, as in Cargo's dev profile, opurs takes tens of times as
long. This makes it fast in dev builds too:

```toml
[profile.dev.package.opurs]
opt-level = 3
```

## Example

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

The crate documentation explains how to choose settings and how to handle lost
packets. It also covers the `multistream`, `projection`, `packet`, `dred` and
`custom` modules. [`examples/`](examples) holds runnable programs.

## Moving from libopus

Most calls of the crates `opus`, `opus2` and `audiopus` have a direct counterpart.
The table has the calls of `opus` and `opus2` that differ more. Some of them look
different again in `audiopus`:

| `opus` and `opus2` | opurs |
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

## Without std

opurs also runs without std, for example on bare metal. The program then provides
a global allocator:

```bash
cargo add opurs --no-default-features --features libm
```

The packets and samples stay those of a build with std.
[PARITY.md](PARITY.md#builds-without-std) lists the systems where this was
checked.

- **SIMD:** add `simd` on aarch64 targets with hardware floating point, such as
  `aarch64-unknown-none`. Its kernels do not compile for soft-float targets, such
  as `aarch64-unknown-none-softfloat` and `x86_64-unknown-none`.
- **DNN features:** they need pointer-width atomics, which `thumbv6m` and
  `riscv32imc` targets lack. `set_dnn_blob` loads the models, because
  `builtin-weights` needs std.
- **Memory:** [BENCHMARKS.md](BENCHMARKS.md#memory) lists the size of a codec, the
  stack of its constructor and the stack of each call, measured on 64-bit systems.
- **Speed:** opurs computes in `f32` and in places in `f64`. CPUs without `f64`
  instructions, such as the Cortex-M4F, compute it in software. The speed on such
  CPUs has not been measured.

## MSRV

Rust 1.89.

## Parity and performance

[PARITY.md](PARITY.md) lists what is ported, how each part is compared with
libopus, and what is not compared yet. [BENCHMARKS.md](BENCHMARKS.md) compares
speed, memory and binary size with the libopus builds people ship.
[DEVELOPMENT.md](DEVELOPMENT.md) covers building, testing and the tools.

## Credits

libopus is the work of the [Xiph.Org Foundation](https://opus-codec.org/) and
the other authors listed in the [LICENSE](LICENSE). opurs started as
[DCNick3's](https://github.com/DCNick3/unsafe-libopus)
[c2rust](https://github.com/immunant/c2rust) translation of libopus.

## License

BSD 3-Clause, as libopus. Opus is subject to the royalty-free patent licenses
which are specified in the file [LICENSE](LICENSE).
