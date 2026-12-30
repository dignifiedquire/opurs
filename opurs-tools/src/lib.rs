//! Tools for comparing opurs with the C reference.

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

mod compare;
pub mod demo;
pub mod packet_parts;
pub mod parity;

pub use compare::{CompareError, CompareParams, CompareResult, opus_compare};
