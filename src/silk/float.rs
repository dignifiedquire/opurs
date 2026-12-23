//! SILK encoder functions with floating-point arithmetic.
//!
//! Upstream C: `silk/float/`

pub(crate) mod encoder_state;
pub(crate) mod gains;
pub(crate) mod lpc;
pub(crate) mod ltp;
pub(crate) mod math;
pub(crate) mod noise_shaping;
pub(crate) mod pitch;
pub(crate) mod prediction;
pub(crate) mod wrappers;
