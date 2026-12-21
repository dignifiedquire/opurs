//! Opus API constants and error codes.
//!
//! Upstream C: `include/opus_defines.h`

pub(crate) const OPUS_OK: i32 = 0;

pub(crate) const OPUS_AUTO: i32 = -1000;
pub(crate) const OPUS_BITRATE_MAX: i32 = -1;

#[cfg(test)]
pub(crate) const OPUS_FRAMESIZE_ARG: i32 = 5000;
