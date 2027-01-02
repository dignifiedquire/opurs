//! The CELT codec, for low-latency and music-optimized audio coding.
// Upstream C: `celt/`

#[cfg(feature = "simd")]
pub(crate) mod simd;

pub(crate) mod allocation;
pub(crate) mod arithmetic;
pub(crate) mod band_quantizer;
pub(crate) mod bands;
pub(crate) mod comb_filter;
pub(crate) mod decoder;
pub(crate) mod encoder;
pub(crate) mod energy_quantizer;
pub(crate) mod fft;
#[cfg(feature = "__fixed-point")]
pub(crate) mod fixed;
pub(crate) mod float_cast;
pub(crate) mod laplace;
pub(crate) mod lpc;
pub(crate) mod math;
pub(crate) mod mdct;
pub(crate) mod mode;
pub(crate) mod pitch;
pub(crate) mod plc;
pub(crate) mod prefilter;
pub(crate) mod pulses;
pub(crate) mod range_coder;
pub(crate) mod rate_control;
pub(crate) mod time_frequency;
pub(crate) mod tone;
pub(crate) mod transient;
pub(crate) mod vq;

pub(crate) use decoder::Decoder;
pub(crate) use encoder::Encoder;
