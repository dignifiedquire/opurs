//! Floating-point energy computation.
//!
//! Upstream c: `silk/float/energy_FLP.c`

use crate::silk::float::inner_product_flp::silk_inner_product_flp_scalar;

/// Returns the sum of squares, in the same order at every SIMD level.
///
/// Upstream c: silk/float/SigProc_FLP.h:silk_energy_FLP
#[must_use]
pub fn silk_energy_flp(data: &[f32]) -> f64 {
    silk_inner_product_flp_scalar(data, data)
}
