//! Pure Rust implementation of the Opus audio codec, bit-exact with libopus 1.6.1.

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
#[allow(dead_code, clippy::upper_case_acronyms)]
mod dnn;

#[cfg_attr(not(feature = "internals"), allow(dead_code))]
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
