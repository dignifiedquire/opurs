//! Tools for comparing opurs with the C reference.

mod compare;
pub mod demo;
pub mod parity;

pub use compare::{CompareParams, CompareResult, opus_compare};
