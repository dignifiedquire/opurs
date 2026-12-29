//! Deep REDundancy (DRED) encoder and decoder.
//!
//! Low-bitrate redundancy coding of speech for the recovery of lost packets,
//! with a rate-distortion-optimized variational autoencoder (RDOVAE).
// Upstream C: `dnn/dred_*.c`, `dnn/dred_*.h`

pub(crate) mod config;
pub(crate) mod decoder;
pub(crate) mod encoder;
pub(crate) mod quantizer;
pub(crate) mod rdovae_dec;
pub(crate) mod rdovae_enc;
pub(crate) mod stats;
