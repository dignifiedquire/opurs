//! Vector and scalar functions.
//!
//! Upstream C: `silk/float/inner_product_FLP.c`
//! Upstream C: `silk/float/SigProc_FLP.h`
//! Upstream C: `silk/float/autocorrelation_FLP.c`
//! Upstream C: `silk/float/energy_FLP.c`

use core::array;
use std::f64::consts::LOG2_10;

#[cfg(feature = "simd")]
use crate::silk::simd;
use crate::{arch::Arch, celt::float_cast::float2int, silk::fixed_point::silk_sat16};

///
/// Inner product of two silk_float arrays, with result as double.
/// When the `simd` feature is enabled, dispatches to AVX2/NEON on supported platforms.
/// Upstream C: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[cfg(feature = "simd")]
#[must_use]
pub fn silk_inner_product_flp(data1: &[f32], data2: &[f32], arch: Arch) -> f64 {
    simd::silk_inner_product_flp(data1, data2, arch)
}

///
/// Inner product of two silk_float arrays, with result as double (scalar-only build).
/// Upstream C: silk/float/SigProc_FLP.h:silk_inner_product_FLP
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

/// Upstream C: silk/float/SigProc_FLP.h:silk_float2short_array
#[inline]
pub(crate) fn silk_float2short_array(out: &mut [i16], input: &[f32]) {
    let length = out.len();
    assert_eq!(length, input.len());

    for k in (0..length).rev() {
        out[k] = silk_sat16(float2int(input[k])) as i16;
    }
}

/// Upstream C: silk/float/SigProc_FLP.h:silk_short2float_array
#[inline]
pub(crate) fn silk_short2float_array(out: &mut [f32], input: &[i16]) {
    let length = out.len();
    assert_eq!(length, input.len());

    for k in (0..length).rev() {
        out[k] = f32::from(input[k]);
    }
}

/// Upstream C: silk/float/SigProc_FLP.h:silk_log2
#[inline]
#[must_use]
pub(crate) fn silk_log2(x: f64) -> f32 {
    (LOG2_10 * x.log10()) as f32
}

/// Upstream C: silk/float/SigProc_FLP.h:silk_sigmoid
#[inline]
#[must_use]
pub(crate) fn silk_sigmoid(x: f32) -> f32 {
    (1.0f64 / (1.0f64 + f64::from(-x).exp())) as f32
}

///
/// Compute autocorrelation
///
/// ```text
/// results          O  result (length correlationCount)
/// inputData        I  input data to correlate
/// inputDataSize    I  length of input
/// correlationCount I  number of correlation taps to compute
/// ```
/// Upstream C: silk/float/autocorrelation_FLP.c:silk_autocorrelation_FLP
pub(crate) fn silk_autocorrelation_flp(results: &mut [f32], input: &[f32], arch: Arch) {
    let results = if results.len() > input.len() {
        &mut results[0..input.len()]
    } else {
        results
    };

    for (_i, y) in (0..).zip(results.iter_mut()) {
        let tail = &input[_i..];
        let head = &input[..tail.len()];
        *y = silk_inner_product_flp(head, tail, arch) as f32;
    }
}

/// Returns the sum of squares, in the same order at every SIMD level.
///
/// Upstream C: silk/float/SigProc_FLP.h:silk_energy_FLP
#[must_use]
pub fn silk_energy_flp(data: &[f32]) -> f64 {
    silk_inner_product_flp_scalar(data, data)
}

/// Upstream C: (Rust-specific helper, no direct C equivalent)
#[must_use]
pub(crate) fn silk_exp2(x: f32) -> f32 {
    2f64.powf(f64::from(x)) as f32
}
