//! Float/int conversion constants.
//!
//! Upstream C: `celt/float_cast.h`

use crate::arch::Arch;

/// Upstream C: celt/float_cast.h:CELT_SIG_SCALE
pub(crate) const CELT_SIG_SCALE: f32 = 32768.0f32;

///
/// Per-sample scalar conversion. On all platforms, C uses `float2int` which is
/// ties-to-even (aarch64: `vcvtns_s32_f32`, x86: `cvtss2si`, or `lrintf`).
/// Upstream C: celt/float_cast.h:FLOAT2INT16
#[inline]
#[must_use]
pub fn float2int16(x: f32) -> i16 {
    let x = x * CELT_SIG_SCALE;
    let x = x.max(-32768.0);
    let x = x.min(32767.0);
    float2int(x) as i16
}

/// Converts the first `cnt` samples of `input` to 16 bits.
///
/// NEON rounds ties away from zero in whole blocks of 16 samples, as C's kernel does. Every other
/// tier rounds them to even.
///
/// Upstream C: celt/mathops.h:celt_float2int16
#[inline]
pub fn float2int16_slice(input: &[f32], output: &mut [i16], cnt: usize, arch: Arch) {
    let (input, output) = (&input[..cnt], &mut output[..cnt]);
    #[cfg(feature = "simd")]
    super::simd::float2int16_slice(input, output, arch);
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        float2int16_slice_scalar(input, output);
    }
}

/// Converts every sample of `input` with [`float2int16`].
///
/// Upstream C: celt/mathops.c:celt_float2int16_c
#[inline]
pub(crate) fn float2int16_slice_scalar(input: &[f32], output: &mut [i16]) {
    for (y, &x) in output.iter_mut().zip(input) {
        *y = float2int16(x);
    }
}

/// Returns C's `(int)x` as the target computes it: x86 gives `i32::MIN` for NaN and values out
/// of range, and other targets saturate, with NaN as 0.
#[cfg(feature = "deep-plc")]
#[inline]
#[must_use]
pub(crate) fn double_to_int(x: f64) -> i32 {
    if cfg!(any(target_arch = "x86", target_arch = "x86_64"))
        && (x.is_nan() || x >= 2_147_483_648.0 || x <= -2_147_483_649.0)
    {
        i32::MIN
    } else {
        x as i32
    }
}

///
/// Matches upstream conversion semantics by target:
/// - x86/x86_64: use SSE `cvtss2si` (honors current MXCSR rounding mode)
/// - other targets: round-to-nearest-even
///
/// Upstream C: celt/float_cast.h:float2int
#[inline]
#[must_use]
pub(crate) fn float2int(x: f32) -> i32 {
    float2int_impl(x)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
#[inline]
#[allow(unsafe_code, reason = "calls SSE intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where SSE is enabled, and both intrinsics only work
    // on register values.
    unsafe {
        use core::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
        _mm_cvtss_si32(_mm_set_ss(x))
    }
}

#[cfg(all(target_arch = "x86", target_feature = "sse"))]
#[inline]
#[allow(unsafe_code, reason = "calls SSE intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where SSE is enabled, and both intrinsics only work
    // on register values.
    unsafe {
        use core::arch::x86::{_mm_cvtss_si32, _mm_set_ss};
        _mm_cvtss_si32(_mm_set_ss(x))
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[allow(unsafe_code, reason = "calls NEON intrinsics")]
fn float2int_impl(x: f32) -> i32 {
    // SAFETY: this function is compiled only where NEON is enabled, and the intrinsic only works on
    // register values.
    unsafe {
        use core::arch::aarch64::vcvtns_s32_f32;
        vcvtns_s32_f32(x)
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse"),
    all(target_arch = "x86", target_feature = "sse"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
#[inline]
fn float2int_impl(x: f32) -> i32 {
    x.round_ties_even() as i32
}
