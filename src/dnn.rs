//! DNN subsystem for neural audio processing.
//!
//! Contains the neural network inference engine and model-specific modules
//! for Deep PLC, DRED, and OSCE features.
// Upstream C: `dnn/`

#[cfg(feature = "osce")]
pub(crate) mod adaptive_filter;
#[cfg(feature = "deep-plc")]
pub(crate) mod burg;
#[cfg(feature = "dred")]
pub(crate) mod dred;
#[cfg(feature = "deep-plc")]
pub(crate) mod fargan;
#[cfg(feature = "deep-plc")]
pub(crate) mod features;
pub(crate) mod kernels;
pub(crate) mod layers;
#[cfg(feature = "osce")]
pub(crate) mod osce;
#[cfg(feature = "deep-plc")]
pub(crate) mod pitchdnn;
#[cfg(feature = "deep-plc")]
pub(crate) mod plc;
pub(crate) mod spectrum;
pub(crate) mod spectrum_tables;
pub(crate) mod weights;

#[cfg(feature = "simd")]
pub(crate) mod simd;
