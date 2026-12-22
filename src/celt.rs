//! CELT codec — low-latency, music-optimized audio coding.
//!
//! Upstream C: `celt/`

#[cfg(feature = "simd")]
pub(crate) mod simd;

pub(crate) mod bands;
pub(crate) mod celt_decoder;
pub(crate) mod celt_encoder;
pub(crate) mod celt_lpc;
pub(crate) mod common;
pub(crate) mod cwrs;
pub(crate) mod entcode;
pub(crate) mod entdec;
pub(crate) mod entenc;
pub(crate) mod kiss_fft;
pub(crate) mod laplace;
pub(crate) mod mathops;
pub(crate) mod mdct;
pub(crate) mod modes;
pub(crate) mod pitch;
pub(crate) mod quant_bands;
pub(crate) mod rate;
pub(crate) mod vq;
// stuff for structs that do not have a clear home, named after the header files
pub(crate) mod float_cast;
