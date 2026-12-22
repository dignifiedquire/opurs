//! DNN subsystem for neural audio processing.
//!
//! Contains the neural network inference engine and model-specific modules
//! for Deep PLC, DRED, and OSCE features.
//!
//! Upstream C: `dnn/`

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod bbwenet_data;
pub(crate) mod burg;
#[cfg(feature = "dred")]
pub(crate) mod dred;
pub(crate) mod fargan;
#[cfg(feature = "builtin-weights")]
pub(crate) mod fargan_data;
pub(crate) mod freq;
pub(crate) mod lpcnet;
pub(crate) mod lpcnet_tables;
#[cfg(feature = "osce")]
pub(crate) mod nndsp;
pub(crate) mod nnet;
#[cfg(feature = "osce")]
pub(crate) mod osce;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod osce_lace_data;
#[cfg(all(feature = "osce", feature = "builtin-weights"))]
pub(crate) mod osce_nolace_data;
pub(crate) mod pitchdnn;
#[cfg(feature = "builtin-weights")]
pub(crate) mod pitchdnn_data;
#[cfg(feature = "builtin-weights")]
pub(crate) mod plc_data;
pub(crate) mod vec;
#[cfg(feature = "builtin-weights")]
pub(crate) mod weights;

#[cfg(feature = "simd")]
pub(crate) mod simd;
