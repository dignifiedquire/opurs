//! Testing and comparison utilities for opurs
//!
//! This module is gated behind the `tools` feature flag.

mod compare;
pub mod demo;
pub mod parity;

pub use compare::{CompareParams, CompareResult, opus_compare};
