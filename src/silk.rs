//! SILK codec, speech-optimized audio coding.
//!
//! Upstream C: `silk/`

pub(crate) mod cng;
pub(crate) mod constants;
pub(crate) mod decoder;
pub(crate) mod decoder_state;
pub(crate) mod encoder;
pub(crate) mod encoder_state;
pub(crate) mod energy;
pub(crate) mod errors;
pub(crate) mod fixed_point;
pub(crate) mod float;
pub(crate) mod gains;
pub(crate) mod indices;
pub(crate) mod lpc;
pub(crate) mod ltp;
pub(crate) mod nlsf;
pub(crate) mod nlsf_codebook;
pub(crate) mod nlsf_tables;
pub(crate) mod nsq;
pub(crate) mod nsq_del_dec;
pub(crate) mod pitch_lags;
pub(crate) mod plc;
pub(crate) mod pulses;
pub(crate) mod resampler;
#[cfg(feature = "simd")]
pub(crate) mod simd;
pub(crate) mod stereo;
pub(crate) mod tuning_parameters;
pub(crate) mod vad;
pub(crate) mod variable_cutoff;

pub(crate) use decoder::Decoder;
pub(crate) use encoder::Encoder;
