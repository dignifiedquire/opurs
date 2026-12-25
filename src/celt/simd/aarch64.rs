//! aarch64 NEON SIMD implementations for CELT functions.
//!
//! Every tier but `Arch::Scalar` uses them.

pub(crate) mod mdct;

use core::arch::aarch64::*;
use std::array;

use crate::celt::float_cast::{SIG_SCALE, float2int16_slice_scalar};

pub(crate) mod postfilter;

/// Loads `v[i..i + 4]`.
#[inline(always)]
fn ld1q(v: &[f32], i: usize) -> float32x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the load reads.
    unsafe { vld1q_f32(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[inline(always)]
fn st1q(v: &mut [f32], i: usize, a: float32x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the store writes.
    unsafe { vst1q_f32(v.as_mut_ptr(), a) }
}

/// Stores `a` into `v[i..i + 8]`.
#[inline(always)]
fn st1q_s16(v: &mut [i16], i: usize, a: int16x8_t) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 integers the store writes.
    unsafe { vst1q_s16(v.as_mut_ptr(), a) }
}

/// Writes the correlations of `x` and `y` at the lags 0 to 3 to `sum`.
///
/// The scalar version adds to `sum`, and rounds after every product, because it
/// has no fused multiply-add.
///
/// Upstream C: celt/arm/celt_neon_intr.c:xcorr_kernel_neon_float
#[target_feature(enable = "neon")]
pub(crate) fn xcorr_kernel_neon(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    // The loads below reach x[len - 1] and y[len + 2], and the last one needs len > 0.
    assert!(len > 0 && x.len() >= len && y.len() >= len + 3);

    let mut yi = 0usize;
    let mut xi_off = 0usize;

    let mut yy = [vdupq_n_f32(0.0); 3];
    let mut yext = [vdupq_n_f32(0.0); 3];
    let mut xx = [vdupq_n_f32(0.0); 2];

    yy[0] = ld1q(y, yi);
    let mut summ = vdupq_n_f32(0.0);

    let mut remaining = len;

    // A step loads 12 values of `y`. With 8 values of `x` left, only 11 are certain to exist.
    while remaining > 8 {
        yi += 4;
        yy[1] = ld1q(y, yi);
        yi += 4;
        yy[2] = ld1q(y, yi);

        xx[0] = ld1q(x, xi_off);
        xi_off += 4;
        xx[1] = ld1q(x, xi_off);
        xi_off += 4;

        // On aarch64, C redefines `vmlaq_lane_f32` as this fused multiply-add.
        summ = vfmaq_lane_f32(summ, yy[0], vget_low_f32(xx[0]), 0);
        yext[0] = vextq_f32(yy[0], yy[1], 1);
        summ = vfmaq_lane_f32(summ, yext[0], vget_low_f32(xx[0]), 1);
        yext[1] = vextq_f32(yy[0], yy[1], 2);
        summ = vfmaq_lane_f32(summ, yext[1], vget_high_f32(xx[0]), 0);
        yext[2] = vextq_f32(yy[0], yy[1], 3);
        summ = vfmaq_lane_f32(summ, yext[2], vget_high_f32(xx[0]), 1);

        summ = vfmaq_lane_f32(summ, yy[1], vget_low_f32(xx[1]), 0);
        yext[0] = vextq_f32(yy[1], yy[2], 1);
        summ = vfmaq_lane_f32(summ, yext[0], vget_low_f32(xx[1]), 1);
        yext[1] = vextq_f32(yy[1], yy[2], 2);
        summ = vfmaq_lane_f32(summ, yext[1], vget_high_f32(xx[1]), 0);
        yext[2] = vextq_f32(yy[1], yy[2], 3);
        summ = vfmaq_lane_f32(summ, yext[2], vget_high_f32(xx[1]), 1);

        yy[0] = yy[2];
        remaining -= 8;
    }

    // This loads 8 values of `y`. With 4 values of `x` left, only 7 are certain to exist.
    if remaining > 4 {
        yi += 4;
        yy[1] = ld1q(y, yi);

        xx[0] = ld1q(x, xi_off);
        xi_off += 4;

        summ = vfmaq_lane_f32(summ, yy[0], vget_low_f32(xx[0]), 0);
        yext[0] = vextq_f32(yy[0], yy[1], 1);
        summ = vfmaq_lane_f32(summ, yext[0], vget_low_f32(xx[0]), 1);
        yext[1] = vextq_f32(yy[0], yy[1], 2);
        summ = vfmaq_lane_f32(summ, yext[1], vget_high_f32(xx[0]), 0);
        yext[2] = vextq_f32(yy[0], yy[1], 3);
        summ = vfmaq_lane_f32(summ, yext[2], vget_high_f32(xx[0]), 1);

        yy[0] = yy[1];
        remaining -= 4;
    }

    // Scalar tail (C: while (--len > 0) { ... } then final element)
    while remaining > 1 {
        remaining -= 1;
        let xx_2 = vdup_n_f32(x[xi_off]);
        xi_off += 1;
        summ = vfmaq_lane_f32(summ, yy[0], xx_2, 0);
        yi += 1;
        yy[0] = ld1q(y, yi);
    }

    // Final element
    let xx_2 = vdup_n_f32(x[xi_off]);
    summ = vfmaq_lane_f32(summ, yy[0], xx_2, 0);

    st1q(sum, 0, summ);
}

/// NEON implementation of `inner_prods`.
///
/// Upstream C: celt/arm/pitch_neon_intr.c:celt_inner_prod_neon
/// Upstream C: celt/arm/pitch_neon_intr.c:dual_inner_prod_neon
#[target_feature(enable = "neon")]
#[must_use]
pub(crate) fn inner_prods_neon<const N: usize>(pairs: [(&[f32], &[f32]); N], n: usize) -> [f32; N] {
    // `map` is not inlined in every build, and the loop then checks every index.
    let pairs: [_; N] = array::from_fn(|k| {
        let (x, y) = pairs[k];
        (x[..n].as_chunks::<4>(), y[..n].as_chunks::<4>())
    });
    let mut sums = [vdupq_n_f32(0.0); N];
    for i in 0..n / 4 {
        for (sum, ((x, _), (y, _))) in sums.iter_mut().zip(pairs) {
            *sum = vfmaq_f32(*sum, ld1q(&x[i], 0), ld1q(&y[i], 0));
        }
    }
    array::from_fn(|k| {
        let sum = vadd_f32(vget_low_f32(sums[k]), vget_high_f32(sums[k]));
        let sum = vget_lane_f32(vpadd_f32(sum, sum), 0);
        let ((_, x), (_, y)) = pairs[k];
        x.iter().zip(y).fold(sum, |sum, (x, y)| sum + x * y)
    })
}

/// NEON implementation of `pitch_xcorr`.
/// Processes 4 correlations at a time using `xcorr_kernel_neon`.
///
/// Upstream C: celt/arm/celt_neon_intr.c:celt_pitch_xcorr_float_neon
#[target_feature(enable = "neon")]
pub(crate) fn pitch_xcorr_neon(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
    let max_pitch = xcorr.len();
    debug_assert!(max_pitch > 0);
    debug_assert!(x.len() >= len);

    let mut i = 0i32;
    while i < max_pitch as i32 - 3 {
        let mut sum = [0.0f32; 4];
        xcorr_kernel_neon(&x[..len], &y[i as usize..], &mut sum, len);
        xcorr[i as usize] = sum[0];
        xcorr[i as usize + 1] = sum[1];
        xcorr[i as usize + 2] = sum[2];
        xcorr[i as usize + 3] = sum[3];
        i += 4;
    }
    while (i as usize) < max_pitch {
        [xcorr[i as usize]] = inner_prods_neon([(x, &y[i as usize..])], len);
        i += 1;
    }
}

/// NEON implementation of `float2int16_slice`.
///
/// Upstream C: celt/arm/celt_neon_intr.c:celt_float2int16_neon
#[target_feature(enable = "neon")]
pub(crate) fn float2int16_slice_neon(input: &[f32], output: &mut [i16]) {
    let convert = |x: float32x4_t| vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(x, SIG_SCALE)));
    // The scalar form rounds ties differently, so the blocks must be C's 16 samples long.
    let mut inputs = input.chunks_exact(16);
    let mut outputs = output.chunks_exact_mut(16);
    for (x, y) in (&mut inputs).zip(&mut outputs) {
        let y0 = vcombine_s16(convert(ld1q(x, 0)), convert(ld1q(x, 4)));
        let y8 = vcombine_s16(convert(ld1q(x, 8)), convert(ld1q(x, 12)));
        st1q_s16(y, 0, y0);
        st1q_s16(y, 8, y8);
    }
    float2int16_slice_scalar(inputs.remainder(), outputs.into_remainder());
}
