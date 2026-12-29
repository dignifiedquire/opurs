//! Encodes and decodes audio in the Opus format, with the same output as libopus.
//!
//! Opus is a lossy codec for speech and music, standardized by the IETF in
//! [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716). It is made for live
//! audio over networks, such as calls, conferences and games, and also suits
//! streaming and stored audio. It reaches from speech at 6 kb/s to stereo music
//! of high quality, and a stream can change its bitrate at any packet.
//!
//! This crate is a port of libopus, the reference implementation of Opus. It is
//! written in Rust and needs no C compiler. Any Opus decoder plays its packets,
//! and it decodes the packets of any Opus encoder.
//!
//! - Speech and music in mono and stereo, at 6 to 510 kb/s
//! - Audio bandwidths of 4 to 20 kHz, and sample rates of 8 to 48 kHz
//! - Packets of 2.5 to 120 ms, and a delay as low as 5 ms
//! - Variable and constant bitrate, and almost no data during silence
//! - Concealment of lost packets, and redundant data to recover them
//! - Up to 255 channels, with layouts for surround sound and Ambisonics
//! - SIMD code for x86, x86_64 and aarch64, and with a nightly compiler also for
//!   [32-bit ARM](#32-bit-arm), selected at run time
//! - Optional Cargo features for 96 kHz audio, neural concealment of losses and
//!   neural enhancement of speech
//!
//! # Example
//!
//! ```
//! use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};
//!
//! let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;
//! encoder.set_bitrate(Bitrate::try_from(32_000)?);
//! let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
//!
//! // A frame of 20 ms has 960 samples at 48 kHz.
//! let frame = [0i16; 960];
//! let mut packet = [0u8; 4000];
//! let len = encoder.encode(&frame, &mut packet)?;
//!
//! // A network or a file carries the first `len` bytes to the decoder.
//! let mut pcm = [0i16; 5760];
//! let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
//! assert_eq!(samples, 960);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Streams
//!
//! Packets depend on the packets before them. Each stream therefore needs an
//! encoder and a decoder of its own, and keeps them from its first packet to
//! its last one.
//!
//! A packet contains neither its length nor its position in the stream. The
//! transport or the file has to deliver both.
//!
//! # Encoding
//!
//! [`Encoder::encode`] turns a frame of samples into a packet. Input at 48 kHz
//! and frames of 20 ms suit most uses. The page of [`Encoder`] has a guide from
//! the first call to the last, and a list of all settings with their defaults.
//!
//! # Choosing settings
//!
//! RFC 6716 gives these bitrates as good ones for frames of 20 ms:
//!
//! | Audio | [`Application`] | [`Bitrate`] |
//! |---|---|---|
//! | Speech up to 4 kHz, as on a telephone | [`Voip`](Application::Voip) | 8 to 12 kb/s |
//! | Speech up to 8 kHz | [`Voip`](Application::Voip) | 16 to 20 kb/s |
//! | Speech up to 20 kHz | [`Voip`](Application::Voip) | 28 to 40 kb/s |
//! | Music in mono | [`Audio`](Application::Audio) | 48 to 64 kb/s |
//! | Music in stereo | [`Audio`](Application::Audio) | 64 to 128 kb/s |
//!
//! Other uses need further settings:
//!
//! - **Low delay:** the codec delays audio by the duration of a frame and by
//!   [`Encoder::lookahead`], together 26.5 ms with 20 ms frames.
//!   [`Application::RestrictedLowDelay`] with frames of 2.5 ms lowers this to
//!   5 ms. Shorter frames need a higher bitrate for the same quality. By the
//!   encoder's own estimate, stereo needs 5 kb/s more with 10 ms frames,
//!   15 kb/s more with 5 ms and 35 kb/s more with 2.5 ms.
//! - **Fixed channel capacity:** [`RateControl::Cbr`] gives every packet the
//!   same length, such as 160 bytes for 64 kb/s and 20 ms. The bitrate does not
//!   cover the headers of the transport. RTP over UDP and IPv4 adds 40 bytes to
//!   each packet, or 16 kb/s with 20 ms frames.
//! - **Little CPU time:** [`Encoder::set_complexity`] trades quality for speed.
//! - **Networks with losses:** see [Lost packets](#lost-packets).
//!
//! # Decoding
//!
//! A decoder converts every packet to its own sample rate and channel count,
//! whatever the encoder used. Packets go in one at a time and in order. Their
//! duration can change at any time, and output for 120 ms has room for all of
//! them. That is 5760 samples per channel at 48 kHz.
//!
//! # Lost packets
//!
//! A decoder needs a call for each lost packet too, or the audio after it comes
//! too early. There are three ways to fill the gap:
//!
//! | Input | Fills | Needs |
//! |---|---|---|
//! | [`Input::Lost`] | Any gap, first with similar sound and then with background noise | Nothing |
//! | [`Input::Fec`], forward error correction | A single packet of speech, from the packet after it | [`Encoder::set_inband_fec`] and [`Encoder::set_packet_loss`] |
//! | `dred` module, deep redundancy | Up to a second of speech, from the packet after it | The feature `dred` and its model on both sides |
//!
//! The noise after a long loss has no end. A program that wants silence has to
//! mute the output itself.
//!
//! Forward error correction (FEC) and deep redundancy (DRED) send the speech a
//! second time, at a lower quality. The copy takes its bits from the bitrate,
//! and the receiver has to hold back its output until the next packet arrives.
//! Up to an expected loss of 5 percent, packets carry FEC only from about
//! 32 kb/s on, and above 5 percent from about 18 kb/s on.
//! [`Encoder::set_inband_fec`] lists the bitrates.
//!
//! This loop decodes a stream with a lost packet:
//!
//! ```
//! use opurs::{
//!     Application, Channels, Decoder, Encoder, InbandFec, Input, PacketLoss, SampleRate,
//! };
//!
//! let mut encoder = Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)?;
//! encoder.set_inband_fec(InbandFec::Enabled);
//! encoder.set_packet_loss(PacketLoss::try_from(10)?);
//! let mut received = Vec::new();
//! for _ in 0..5 {
//!     let mut packet = vec![0u8; 4000];
//!     let len = encoder.encode(&[0i16; 320], &mut packet)?;
//!     packet.truncate(len);
//!     received.push(Some(packet));
//! }
//! received[2] = None;
//!
//! let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono)?;
//! let mut pcm = [0i16; 320];
//! let mut samples = 0;
//! for (i, packet) in received.iter().enumerate() {
//!     let input = match (packet, received.get(i + 1)) {
//!         (Some(packet), _) => Input::Packet(packet),
//!         (None, Some(Some(next))) => Input::Fec(next),
//!         (None, _) => Input::Lost,
//!     };
//!     samples += decoder.decode(input, &mut pcm)?;
//! }
//! assert_eq!(samples, 5 * 320);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Bit-exactness
//!
//! Packets and samples equal those of libopus, bit for bit, for the same input,
//! settings and CPU. Tests compare the two, including concealed losses and the
//! neural features. They use a floating-point build of a version after the last
//! release, so the output of a released libopus can differ.
//! [PARITY.md](https://github.com/dignifiedquire/opurs/blob/main/PARITY.md)
//! lists the version, the changes, the few exceptions and the parts without a
//! comparison.
//!
//! # Limits
//!
//! - **Packets only:** files such as Ogg and WebM, protocols such as RTP, and
//!   jitter buffers need other crates. An
//!   [example](https://github.com/dignifiedquire/opurs/blob/main/examples/ogg_opus.rs)
//!   writes and reads an Ogg file with the crate `ogg`.
//! - **No resampler:** audio at another sample rate, such as 44.1 kHz, has to
//!   be converted before the encoder.
//! - **No checksums:** the format has none, so a damaged packet can decode into
//!   noise.
//! - **Differences between CPUs:** the SIMD code of each architecture rounds in
//!   its own way, as in libopus. The same input can therefore give other bytes
//!   on another CPU. Every decoder plays them.
//! - **Floating point only:** there is no fixed-point build for CPUs without
//!   floating-point instructions.
//!
//! # Errors, memory and threads
//!
//! Calls return an [`Error`] for invalid arguments and malformed packets. A
//! rejected frame or packet does not affect the ones after it. No input should
//! cause a panic, and tests and fuzzers run the codec with random packets,
//! signals and settings.
//!
//! Some enums, such as [`Error`] and [`SampleRate`], are `#[non_exhaustive]`. A
//! `match` on them needs an arm for other values, because a new version can add
//! some. The feature `qext` adds a sample rate for the whole program, also if
//! only another crate enables it.
//!
//! [`Encoder`] and [`Decoder`] allocate memory when they are created, and when
//! a call needs more than all calls before it. An example is the first call
//! with a longer frame. Further calls with the same frame size and settings
//! allocate nothing. The same is true for the decoders of [`multistream`] and
//! [`projection`].
//!
//! Without the neural features, an [`Encoder`] has 49 kB and a [`Decoder`] 10 kB,
//! apart from their heap memory. A [`Box`](std::boxed::Box) keeps them small in an
//! enum or in an async task. The constructors need more stack than other calls,
//! about 220 kB for an encoder and 45 kB for a decoder, and 280 kB and 72 kB in a
//! dev build. [BENCHMARKS.md] lists the stack of each call.
//!
//! [BENCHMARKS.md]: https://github.com/dignifiedquire/opurs/blob/main/BENCHMARKS.md#memory
//!
//! [`Encoder`] and [`Decoder`] are [`Send`] and [`Sync`], so different streams
//! can run on different threads.
//!
//! # Modules
//!
//! - [`multistream`]: several mono and stereo streams in one packet, for
//!   surround sound.
//! - [`projection`]: Ambisonics coded through mixing and demixing matrices.
//! - [`packet`]: packet parsing, repacketizing, padding and soft clipping.
//! - `dred` (feature `dred`): neural redundancy for recovering lost packets.
//! - [`custom`]: the CELT-only Opus Custom codec.
//!
//! # Without std
//!
//! The crate works without std when the feature `libm` replaces the default feature `std`. The
//! program then has to provide a global allocator. Packets and samples stay the same, and
//! [PARITY.md] lists the systems where this was checked.
//!
//! ```sh
//! cargo add opurs --no-default-features --features libm
//! ```
//!
//! On aarch64 and x86_64, the feature `simd` needs a target with hardware floating point. The DNN
//! features `deep-plc`, `dred` and `osce` need pointer-width atomics. Their models come from
//! `set_dnn_blob`, because the feature `builtin-weights` turns on `std`.
//!
//! # 32-bit ARM
//!
//! The NEON kernels need the feature `nightly`, a nightly compiler and a target with ARMv7.
//! Without them, opurs runs its scalar code. Without `std`, it does so too unless the target
//! includes NEON, because it cannot ask Linux for the features of the CPU. A stable compiler
//! rejects the feature on this target, also as part of `--all-features`. A crate that enables it
//! does so for the whole program.
//!
//! [PARITY.md]: https://github.com/dignifiedquire/opurs/blob/main/PARITY.md#builds-without-std

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
    all(feature = "nightly", target_arch = "arm"),
    feature(arm_target_feature, stdarch_arm_neon_intrinsics)
)]
#![cfg_attr(
    all(target_arch = "arm", not(all(feature = "simd", target_feature = "v7"))),
    allow(
        unused_features,
        reason = "the NEON kernels need the `simd` feature and ARMv7"
    )
)]
#![deny(
    clippy::alloc_instead_of_core,
    clippy::expect_used,
    clippy::panic,
    clippy::std_instead_of_alloc,
    clippy::std_instead_of_core,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]
#![cfg_attr(
    not(feature = "__hot-functions"),
    allow(
        unreachable_pub,
        reason = "`internals` and its `hot_functions` module export these items"
    )
)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("opurs needs the feature `std`, or the feature `libm` for builds without std");

extern crate alloc;
#[cfg(any(feature = "std", opurs_ent_dump, opurs_osce_dump))]
extern crate std;

mod enums;
mod error;
#[cfg(feature = "std")]
mod float;
#[cfg(not(feature = "std"))]
use libm as float;

mod celt;
pub mod custom;
#[cfg(feature = "dred")]
pub mod dred;
#[cfg(feature = "__internals")]
#[doc(hidden)]
pub mod internals;
pub mod multistream;
mod opus;
pub mod packet;
pub mod projection;
mod silk;
#[cfg(test)]
#[path = "../tests/test_common/rng.rs"]
mod test_rng;
mod version;

#[cfg(any(feature = "deep-plc", feature = "osce"))]
mod dnn;

mod arch;

#[cfg(feature = "dred")]
pub use enums::DredDuration;
#[cfg(feature = "osce")]
pub use enums::OsceBwe;
#[cfg(feature = "qext")]
pub use enums::Qext;
pub use enums::{
    Application, Bandwidth, Bitrate, Channels, Complexity, Dtx, Extensions, FrameDuration,
    InbandFec, LsbDepth, Mode, PacketLoss, PhaseInversion, Prediction, RateControl, SampleRate,
    Signal,
};
pub use error::{Error, Result};

pub use crate::{
    opus::{
        decoder::{Decoder, Input},
        encoder::Encoder,
    },
    version::opus_get_version_string as version,
};
