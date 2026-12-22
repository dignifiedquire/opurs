//! aarch64 NEON SIMD implementations for CELT functions.
//!
//! NEON is always available on aarch64, so these are selected at compile time
//! (no runtime detection needed).

use core::arch::aarch64::*;

use crate::celt::float_cast::{CELT_SIG_SCALE, celt_float2int16_scalar};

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

/// NEON implementation of `xcorr_kernel`.
/// Port of `celt/arm/celt_neon_intr.c:xcorr_kernel_neon_float`.
#[target_feature(enable = "neon")]
pub(crate) fn xcorr_kernel_neon(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    // The loads below reach x[len - 1] and y[len + 2]; the final-element load needs len > 0.
    assert!(len > 0 && x.len() >= len && y.len() >= len + 3);

    let mut yi = 0usize;
    let mut xi_off = 0usize;

    let mut yy = [vdupq_n_f32(0.0); 3];
    let mut yext = [vdupq_n_f32(0.0); 3];
    let mut xx = [vdupq_n_f32(0.0); 2];

    yy[0] = ld1q(y, yi);
    let mut summ = vdupq_n_f32(0.0);

    let mut remaining = len;

    // Process 8 elements at a time (C: while (len > 8))
    while remaining > 8 {
        yi += 4;
        yy[1] = ld1q(y, yi);
        yi += 4;
        yy[2] = ld1q(y, yi);

        xx[0] = ld1q(x, xi_off);
        xi_off += 4;
        xx[1] = ld1q(x, xi_off);
        xi_off += 4;

        // C: vmlaq_lane_f32 → vfmaq_lane_f32 (FMA remapping)
        // Uses float32x2_t from vget_low/vget_high, lane 0 or 1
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

    // Process 4 more elements if available (C: if (len > 4))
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

/// NEON implementation of `celt_inner_prod`.
/// Port of `celt/arm/pitch_neon_intr.c:celt_inner_prod_neon`.
///
/// # Safety
/// Requires aarch64 NEON (always available on aarch64).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn celt_inner_prod_neon(x: &[f32], y: &[f32], n: usize) -> f32 {
    assert!(x.len() >= n && y.len() >= n);
    // SAFETY: the assert above keeps every load below inside x[..n] and y[..n].
    unsafe {
        let mut xy_f32x4 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        // Process 8 floats at a time with ONE accumulator (matching C exactly)
        while i + 7 < n {
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i));
            let y_f32x4 = vld1q_f32(y.as_ptr().add(i));
            xy_f32x4 = vfmaq_f32(xy_f32x4, x_f32x4, y_f32x4);
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i + 4));
            let y_f32x4 = vld1q_f32(y.as_ptr().add(i + 4));
            xy_f32x4 = vfmaq_f32(xy_f32x4, x_f32x4, y_f32x4);
            i += 8;
        }

        // Process remaining 4
        if n - i >= 4 {
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i));
            let y_f32x4 = vld1q_f32(y.as_ptr().add(i));
            xy_f32x4 = vfmaq_f32(xy_f32x4, x_f32x4, y_f32x4);
            i += 4;
        }

        // Horizontal sum
        let xy_f32x2 = vadd_f32(vget_low_f32(xy_f32x4), vget_high_f32(xy_f32x4));
        let xy_f32x2 = vpadd_f32(xy_f32x2, xy_f32x2);
        let mut xy = vget_lane_f32(xy_f32x2, 0);

        // Handle remaining elements
        while i < n {
            xy += *x.get_unchecked(i) * *y.get_unchecked(i);
            i += 1;
        }

        xy
    }
}

/// NEON implementation of `dual_inner_prod`.
/// Port of `celt/arm/pitch_neon_intr.c:dual_inner_prod_neon` (float path).
///
/// # Safety
/// Requires aarch64 NEON (always available on aarch64).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dual_inner_prod_neon(
    x: &[f32],
    y01: &[f32],
    y02: &[f32],
    n: usize,
) -> (f32, f32) {
    assert!(x.len() >= n && y01.len() >= n && y02.len() >= n);
    // SAFETY: the assert above keeps every load below inside x[..n], y01[..n] and y02[..n].
    unsafe {
        let mut xy01_f32x4 = vdupq_n_f32(0.0);
        let mut xy02_f32x4 = vdupq_n_f32(0.0);
        let mut i = 0usize;

        // Process 8 at a time with interleaved accumulation (matching C exactly)
        while i + 7 < n {
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i));
            let y01_f32x4 = vld1q_f32(y01.as_ptr().add(i));
            let y02_f32x4 = vld1q_f32(y02.as_ptr().add(i));
            xy01_f32x4 = vfmaq_f32(xy01_f32x4, x_f32x4, y01_f32x4);
            xy02_f32x4 = vfmaq_f32(xy02_f32x4, x_f32x4, y02_f32x4);
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i + 4));
            let y01_f32x4 = vld1q_f32(y01.as_ptr().add(i + 4));
            let y02_f32x4 = vld1q_f32(y02.as_ptr().add(i + 4));
            xy01_f32x4 = vfmaq_f32(xy01_f32x4, x_f32x4, y01_f32x4);
            xy02_f32x4 = vfmaq_f32(xy02_f32x4, x_f32x4, y02_f32x4);
            i += 8;
        }

        // Process remaining 4
        if n - i >= 4 {
            let x_f32x4 = vld1q_f32(x.as_ptr().add(i));
            let y01_f32x4 = vld1q_f32(y01.as_ptr().add(i));
            let y02_f32x4 = vld1q_f32(y02.as_ptr().add(i));
            xy01_f32x4 = vfmaq_f32(xy01_f32x4, x_f32x4, y01_f32x4);
            xy02_f32x4 = vfmaq_f32(xy02_f32x4, x_f32x4, y02_f32x4);
            i += 4;
        }

        // Horizontal sum for xy01
        let xy01_f32x2 = vadd_f32(vget_low_f32(xy01_f32x4), vget_high_f32(xy01_f32x4));
        let xy01_f32x2 = vpadd_f32(xy01_f32x2, xy01_f32x2);
        let mut xy01 = vget_lane_f32(xy01_f32x2, 0);

        // Horizontal sum for xy02
        let xy02_f32x2 = vadd_f32(vget_low_f32(xy02_f32x4), vget_high_f32(xy02_f32x4));
        let xy02_f32x2 = vpadd_f32(xy02_f32x2, xy02_f32x2);
        let mut xy02 = vget_lane_f32(xy02_f32x2, 0);

        // Handle remaining elements
        while i < n {
            let xi = *x.get_unchecked(i);
            xy01 += xi * *y01.get_unchecked(i);
            xy02 += xi * *y02.get_unchecked(i);
            i += 1;
        }

        (xy01, xy02)
    }
}

/// NEON implementation of `celt_pitch_xcorr`.
/// Processes 4 correlations at a time using `xcorr_kernel_neon`.
#[target_feature(enable = "neon")]
pub(crate) fn celt_pitch_xcorr_neon(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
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
        // SAFETY: this function runs with NEON enabled, and the kernel checks that x and the
        // shifted y hold len values.
        xcorr[i as usize] = unsafe { celt_inner_prod_neon(x, &y[i as usize..], len) };
        i += 1;
    }
}

/// NEON implementation of `celt_float2int16`.
/// Port of `celt/arm/celt_neon_intr.c:celt_float2int16_neon`.
#[target_feature(enable = "neon")]
pub fn celt_float2int16_neon(input: &[f32], output: &mut [i16]) {
    let convert = |x: float32x4_t| vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(x, CELT_SIG_SCALE)));
    // The scalar form rounds ties differently, so the blocks must be C's 16 samples long.
    let mut inputs = input.chunks_exact(16);
    let mut outputs = output.chunks_exact_mut(16);
    for (x, y) in (&mut inputs).zip(&mut outputs) {
        let y0 = vcombine_s16(convert(ld1q(x, 0)), convert(ld1q(x, 4)));
        let y8 = vcombine_s16(convert(ld1q(x, 8)), convert(ld1q(x, 12)));
        st1q_s16(y, 0, y0);
        st1q_s16(y, 8, y8);
    }
    celt_float2int16_scalar(inputs.remainder(), outputs.into_remainder());
}
