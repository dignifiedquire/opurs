//! A Rust port of libopus, bit-exact with C's float build at upstream commit `02ba31e1`.
//!
//! Opus is a lossy codec for speech and music. It codes audio at 6 to 510 kb/s with a bandwidth
//! of 4 to 20 kHz, in packets of 2.5 to 120 ms.
//!
//! [`Encoder`] compresses interleaved PCM into Opus packets, and [`Decoder`] turns packets back
//! into PCM. The frame size of each call is the length of its PCM slice divided by the channel
//! count. Settings take typed values such as [`Bitrate`] and [`Complexity`].
//!
//! ```
//! use opurs::{Application, Bitrate, Channels, Decoder, Encoder, Input, SampleRate};
//!
//! let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;
//! encoder.set_bitrate(Bitrate::try_from(24_000)?);
//! let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
//!
//! // A 20 ms frame at 48 kHz.
//! let mut packet = [0u8; 1500];
//! let len = encoder.encode(&[0i16; 960], &mut packet)?;
//!
//! let mut pcm = [0i16; 960];
//! let samples = decoder.decode(Input::Packet(&packet[..len]), &mut pcm)?;
//! assert_eq!(samples, 960);
//! # Ok::<(), opurs::Error>(())
//! ```
//!
//! # Streams
//!
//! Packets depend on the packets before them. Each stream therefore needs an encoder and a
//! decoder of its own, and keeps them from its first packet to its last one. Different streams
//! can run on different threads.
//!
//! A packet contains neither its length nor its position in the stream. The transport has to
//! deliver both.
//!
//! # Encoding
//!
//! 48 kHz and frames of 20 ms suit most uses. Stereo input is safe at any bitrate, because the
//! encoder lowers the bandwidth and the channel count itself when bits are scarce.
//! [`Application`] selects what the encoder favors, and [`FrameDuration`] lists the frame sizes.
//!
//! Every setting starts at a recommended value. Most programs set only the [`Bitrate`], and some
//! also the [`Complexity`] and the [`Signal`]. A setting can change between any two packets,
//! except the application.
//!
//! A packet buffer of 4000 bytes has room for 60 ms at any bitrate, except with the quality
//! extension. A shorter buffer caps the bitrate, but [`Encoder::set_bitrate`] controls the bitrate
//! better.
//!
//! # Decoding
//!
//! A decoder converts any packet to its own sample rate and channel count, whatever the encoder
//! used. Packets go in one by one and in order. Their duration can change at any time, and PCM
//! for 120 ms has room for all of them. That is 5760 samples per channel at 48 kHz.
//!
//! [`Input::Lost`] conceals a lost packet, and [`Input::Fec`] recovers it from the packet after
//! it. Recovery needs [`InbandFec`] in the encoder, and a receiver holding back its output by at
//! least one packet.
//!
//! # Modules
//!
//! The modules hold the other codecs and the packet tools:
//!
//! - [`multistream`]: several mono and stereo streams in one packet, for surround audio.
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
//! ```toml
//! [dependencies]
//! opurs = { git = "https://github.com/dignifiedquire/opurs", default-features = false, features = ["libm"] }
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
    not(feature = "hot-functions"),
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
#[cfg(feature = "std")]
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
#[cfg(feature = "internals")]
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
