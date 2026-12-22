//! A Rust port of libopus 1.6.1, bit-exact with the C reference's float build.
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
//! The modules hold the other codecs and the packet tools:
//!
//! - [`multistream`]: several mono and stereo streams in one packet, for surround audio.
//! - [`projection`]: Ambisonics coded through mixing and demixing matrices.
//! - [`packet`]: packet parsing, repacketizing, padding and soft clipping.
//! - `dred` (feature `dred`): neural redundancy for recovering lost packets.
//! - [`custom`]: the CELT-only Opus Custom codec.

#![deny(
    clippy::expect_used,
    clippy::panic,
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
#![cfg_attr(
    not(feature = "internals"),
    warn(
        clippy::must_use_candidate,
        clippy::return_self_not_must_use,
        missing_copy_implementations,
        missing_debug_implementations,
        unnameable_types,
        reason = "`internals` exports items that no user of the crate sees"
    )
)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme {}

mod enums;
mod error;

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

#[cfg(feature = "deep-plc")]
#[allow(
    dead_code,
    clippy::upper_case_acronyms,
    reason = "each DNN feature uses a part of these modules, and the types mirror C's"
)]
mod dnn;

#[cfg_attr(
    not(feature = "internals"),
    allow(dead_code, reason = "used through `internals`")
)]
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
    celt::common::opus_get_version_string as version,
    opus::{
        opus_decoder::{Decoder, Input},
        opus_encoder::Encoder,
    },
};
