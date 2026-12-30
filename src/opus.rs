//! Opus integration layer that combines CELT and SILK, and handles mode switching and packets.
// Upstream C: `src/`

#![forbid(unsafe_code)]
#![warn(clippy::cast_sign_loss)]

pub(crate) mod activity;
pub(crate) mod analysis;
pub(crate) mod decoder;
pub(crate) mod downmix;
#[cfg(feature = "dred")]
pub(crate) mod dred;
pub(crate) mod encode_vec;
pub(crate) mod encoder;
pub(crate) mod extensions;
pub(crate) mod fades;
pub(crate) mod filters;
pub(crate) mod multistream;
pub(crate) mod packet;
pub(crate) mod projection;
pub(crate) mod rate_control;
pub(crate) mod redundancy;
pub(crate) mod repacketizer;
pub(crate) mod soft_clip;
pub(crate) mod stereo_width;

pub(crate) use decoder::Decoder;
pub(crate) use encoder::Encoder;
