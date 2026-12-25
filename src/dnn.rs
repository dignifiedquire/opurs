//! DNN subsystem for neural audio processing.
//!
//! Contains the neural network inference engine and model-specific modules
//! for Deep PLC, DRED, and OSCE features.
//!
//! Upstream C: `dnn/`

#[cfg(feature = "osce")]
pub(crate) mod adaptive_filter;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod bbwenet_data;
#[cfg(feature = "deep-plc")]
pub(crate) mod burg;
#[cfg(feature = "dred")]
pub(crate) mod dred;
#[cfg(feature = "deep-plc")]
pub(crate) mod fargan;
#[cfg(all(feature = "deep-plc", feature = "builtin-weights"))]
pub(crate) mod fargan_data;
#[cfg(feature = "deep-plc")]
pub(crate) mod features;
pub(crate) mod kernels;
pub(crate) mod layers;
#[cfg(feature = "osce")]
pub(crate) mod osce;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod osce_lace_data;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod osce_nolace_data;
#[cfg(feature = "deep-plc")]
pub(crate) mod pitchdnn;
#[cfg(all(feature = "deep-plc", feature = "builtin-weights"))]
pub(crate) mod pitchdnn_data;
#[cfg(feature = "deep-plc")]
pub(crate) mod plc;
#[cfg(all(feature = "deep-plc", feature = "builtin-weights"))]
pub(crate) mod plc_data;
pub(crate) mod spectrum;
pub(crate) mod spectrum_tables;
pub(crate) mod weights;

#[cfg(feature = "simd")]
pub(crate) mod simd;
