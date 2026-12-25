//! Tools for comparing opurs with the C reference.

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

#[cfg(all(feature = "libm", not(feature = "std")))]
const _: () = assert!(
    !opurs::internals::HAS_STD,
    "another feature turned on std in opurs"
);

mod compare;
pub mod demo;
pub mod parity;

pub use compare::{CompareError, CompareParams, CompareResult, opus_compare};
