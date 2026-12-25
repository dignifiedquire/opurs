//! aarch64 NEON SIMD implementations for CELT functions without a 32-bit counterpart in C.
//!
//! Every tier but `Arch::Scalar` uses them.

pub(crate) mod mdct;
pub(crate) mod postfilter;
