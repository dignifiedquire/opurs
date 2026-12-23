//! SILK math operations.
//!
//! Upstream C: (no direct C equivalent, SILK-specific math)

/// Upstream C: (Rust-specific helper, no direct C equivalent)
#[must_use]
pub(crate) fn silk_exp2(x: f32) -> f32 {
    2f64.powf(f64::from(x)) as f32
}
