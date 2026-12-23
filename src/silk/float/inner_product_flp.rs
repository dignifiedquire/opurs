//! Floating-point inner product.
//!
//! Upstream c: `silk/float/inner_product_FLP.c`

use core::array;

use crate::arch::Arch;
#[cfg(feature = "simd")]
use crate::silk::simd;

///
/// Inner product of two silk_float arrays, with result as double.
/// When the `simd` feature is enabled, dispatches to AVX2/NEON on supported platforms.
/// Upstream c: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[cfg(feature = "simd")]
#[must_use]
pub fn silk_inner_product_flp(data1: &[f32], data2: &[f32], arch: Arch) -> f64 {
    simd::silk_inner_product_flp(data1, data2, arch)
}

///
/// Inner product of two silk_float arrays, with result as double (scalar-only build).
/// Upstream c: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[cfg(not(feature = "simd"))]
#[must_use]
pub fn silk_inner_product_flp(data1: &[f32], data2: &[f32], _arch: Arch) -> f64 {
    silk_inner_product_flp_scalar(data1, data2)
}

/// Returns the inner product as C's scalar code sums it, four products at a time.
///
/// The encoder's output depends on this order.
#[must_use]
pub fn silk_inner_product_flp_scalar(data1: &[f32], data2: &[f32]) -> f64 {
    let len = data1.len().min(data2.len());
    let (blocks1, tail1) = data1[..len].as_chunks::<8>();
    let (blocks2, tail2) = data2[..len].as_chunks::<8>();
    let mut result = 0.0;
    for (x, y) in blocks1.iter().zip(blocks2) {
        // The compiler deinterleaves both inputs if the products are written into the sums.
        let p: [f64; 8] = array::from_fn(|i| f64::from(x[i]) * f64::from(y[i]));
        result += p[0] + p[1] + p[2] + p[3];
        result += p[4] + p[5] + p[6] + p[7];
    }
    let (blocks1, tail1) = tail1.as_chunks::<4>();
    let (blocks2, tail2) = tail2.as_chunks::<4>();
    for (x, y) in blocks1.iter().zip(blocks2) {
        result += f64::from(x[0]) * f64::from(y[0])
            + f64::from(x[1]) * f64::from(y[1])
            + f64::from(x[2]) * f64::from(y[2])
            + f64::from(x[3]) * f64::from(y[3]);
    }
    for (&x, &y) in tail1.iter().zip(tail2) {
        result += f64::from(x) * f64::from(y);
    }
    result
}
