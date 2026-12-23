//! DRED (Deep REDundancy) encoder and decoder.
//!
//! Provides deep redundancy coding for packet loss recovery using
//! RDOVAE (Rate-Distortion Optimized Variational AutoEncoder).
//!
//! Upstream C: `dnn/dred_*.c`, `dnn/dred_*.h`

pub(crate) mod config;
pub(crate) mod decoder;
pub(crate) mod encoder;
pub(crate) mod quantizer;
pub(crate) mod rdovae_dec;
#[cfg(feature = "builtin-weights")]
pub(crate) mod rdovae_dec_data;
pub(crate) mod rdovae_enc;
#[cfg(feature = "builtin-weights")]
pub(crate) mod rdovae_enc_data;
pub(crate) mod stats;
