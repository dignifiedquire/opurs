//! Errors of the demo programs.

use std::{io, path::PathBuf};

/// A failure that ends a demo run.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Error writing: {0}")]
    Write(#[from] io::Error),
    #[error("Cannot create encoder: {}", opus_strerror(*.0))]
    EncoderCreate(i32),
    #[error("Cannot create decoder: {}", opus_strerror(*.0))]
    DecoderCreate(i32),
    #[error("Cannot load the DNN weights: {}", opus_strerror(*.0))]
    Weights(i32),
    #[error("Cannot read the DNN weights file {}: {source}", path.display())]
    WeightsFile { path: PathBuf, source: io::Error },
    #[error("Invalid multistream layout: {0}")]
    Layout(&'static str),
    #[error("{0} is not supported here")]
    Unsupported(&'static str),
    #[error("The bitstream ends inside a packet")]
    Truncated,
    #[error("opus_decode() failed: {}", opus_strerror(*.0))]
    Decode(i32),
    #[error("opus_encode() returned {0}")]
    Encode(i32),
    #[error(
        "Error: Range coder state mismatch between encoder and decoder in frame {frame}: \
         0x{encoder:8x} vs 0x{decoder:8x}"
    )]
    RangeMismatch {
        frame: i32,
        encoder: u32,
        decoder: u32,
    },
}

/// Returns C's message for an error code.
///
/// Upstream C: celt/celt.c:opus_strerror
pub(super) fn opus_strerror(error: i32) -> &'static str {
    const ERROR_STRINGS: [&str; 8] = [
        "success",
        "invalid argument",
        "buffer too small",
        "internal error",
        "corrupted stream",
        "request not implemented",
        "invalid state",
        "memory allocation failed",
    ];
    if !(-7..=0).contains(&error) {
        "unknown error"
    } else {
        ERROR_STRINGS[-error as usize]
    }
}
