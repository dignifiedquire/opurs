//! Floating-point signal processing utilities.
//!
//! Upstream c: `silk/float/SigProc_FLP.h`

use std::f64::consts::LOG2_10;

use crate::{celt::float_cast::float2int, silk::sigproc_fix::silk_sat16};

/// Upstream c: silk/float/SigProc_FLP.h:silk_float2int
#[inline]
#[must_use]
pub(crate) fn silk_float2int(x: f32) -> i32 {
    float2int(x)
}

/// Upstream c: silk/float/SigProc_FLP.h:silk_float2short_array
#[inline]
pub(crate) fn silk_float2short_array(out: &mut [i16], input: &[f32]) {
    let length = out.len();
    assert_eq!(length, input.len());

    for k in (0..length).rev() {
        out[k] = silk_sat16(float2int(input[k])) as i16;
    }
}

/// Upstream c: silk/float/SigProc_FLP.h:silk_short2float_array
#[inline]
pub(crate) fn silk_short2float_array(out: &mut [f32], input: &[i16]) {
    let length = out.len();
    assert_eq!(length, input.len());

    for k in (0..length).rev() {
        out[k] = f32::from(input[k]);
    }
}

/// Upstream c: silk/float/SigProc_FLP.h:silk_log2
#[inline]
#[must_use]
pub(crate) fn silk_log2(x: f64) -> f32 {
    (LOG2_10 * x.log10()) as f32
}

/// Upstream c: silk/float/SigProc_FLP.h:silk_sigmoid
#[inline]
#[must_use]
pub(crate) fn silk_sigmoid(x: f32) -> f32 {
    (1.0f64 / (1.0f64 + f64::from(-x).exp())) as f32
}
