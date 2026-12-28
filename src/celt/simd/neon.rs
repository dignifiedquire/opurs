//! NEON SIMD implementations for CELT functions on aarch64 and 32-bit ARM.
//!
//! On 32-bit ARM, NEON replaces subnormal numbers by zero, and the scalar unit does not. LLVM may
//! use NEON for a scalar minimum or maximum in a function that enables it, so the callers do that
//! work for the samples after the last whole block.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
// C fuses the multiply-adds on aarch64 only.
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{vfmaq_f32 as mul_add, vfmaq_lane_f32 as mul_add_lane};
#[cfg(target_arch = "arm")]
use core::arch::arm::*;
#[cfg(target_arch = "arm")]
use core::arch::arm::{vmlaq_f32 as mul_add, vmlaq_lane_f32 as mul_add_lane};
use core::array;

use crate::celt::float_cast::SIG_SCALE;
#[cfg(target_arch = "arm")]
use crate::celt::math::Peaks;

/// Scales samples to 16 bits and rounds them to the nearest integers, ties away from zero.
///
/// On 32-bit ARM, the largest number below a half becomes 1, as in C.
// Upstream C: celt/arm/mathops_arm.h:vroundf
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn scale_to_i32(x: float32x4_t) -> int32x4_t {
    #[cfg(target_arch = "aarch64")]
    return vcvtaq_s32_f32(vmulq_n_f32(x, SIG_SCALE));
    // LLVM converts lane by lane without a fixed point, so the last doubling happens there.
    #[cfg(target_arch = "arm")]
    {
        let x = vmulq_n_f32(x, SIG_SCALE / 2.0);
        let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
        let quarter = vorrq_u32(vreinterpretq_u32_f32(vdupq_n_f32(0.25)), sign);
        vcvtq_n_s32_f32::<1>(vaddq_f32(x, vreinterpretq_f32_u32(quarter)))
    }
}

/// Loads `v[i..i + 4]`.
#[cfg_attr(target_arch = "aarch64", inline(always))]
#[cfg_attr(target_arch = "arm", inline, target_feature(enable = "neon,v7"))]
#[must_use]
pub(super) fn ld1q(v: &[f32], i: usize) -> float32x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the load reads.
    unsafe { vld1q_f32(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[cfg_attr(target_arch = "aarch64", inline(always))]
#[cfg_attr(target_arch = "arm", inline, target_feature(enable = "neon,v7"))]
pub(super) fn st1q(v: &mut [f32], i: usize, a: float32x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the store writes.
    unsafe { vst1q_f32(v.as_mut_ptr(), a) }
}

/// Stores `a` into `v[i..i + 8]`.
#[cfg_attr(target_arch = "aarch64", inline(always))]
#[cfg_attr(target_arch = "arm", inline, target_feature(enable = "neon,v7"))]
fn st1q_s16(v: &mut [i16], i: usize, a: int16x8_t) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 integers the store writes.
    unsafe { vst1q_s16(v.as_mut_ptr(), a) }
}

/// Writes the correlations of `x` and `y` at the lags 0 to 3 to `sum`.
///
/// The scalar version adds to `sum`, and rounds after every product, because it
/// has no fused multiply-add.
// Upstream C: celt/arm/celt_neon_intr.c:xcorr_kernel_neon_float
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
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

        summ = mul_add_lane(summ, yy[0], vget_low_f32(xx[0]), 0);
        yext[0] = vextq_f32(yy[0], yy[1], 1);
        summ = mul_add_lane(summ, yext[0], vget_low_f32(xx[0]), 1);
        yext[1] = vextq_f32(yy[0], yy[1], 2);
        summ = mul_add_lane(summ, yext[1], vget_high_f32(xx[0]), 0);
        yext[2] = vextq_f32(yy[0], yy[1], 3);
        summ = mul_add_lane(summ, yext[2], vget_high_f32(xx[0]), 1);

        summ = mul_add_lane(summ, yy[1], vget_low_f32(xx[1]), 0);
        yext[0] = vextq_f32(yy[1], yy[2], 1);
        summ = mul_add_lane(summ, yext[0], vget_low_f32(xx[1]), 1);
        yext[1] = vextq_f32(yy[1], yy[2], 2);
        summ = mul_add_lane(summ, yext[1], vget_high_f32(xx[1]), 0);
        yext[2] = vextq_f32(yy[1], yy[2], 3);
        summ = mul_add_lane(summ, yext[2], vget_high_f32(xx[1]), 1);

        yy[0] = yy[2];
        remaining -= 8;
    }

    // This loads 8 values of `y`. With 4 values of `x` left, only 7 are certain to exist.
    if remaining > 4 {
        yi += 4;
        yy[1] = ld1q(y, yi);

        xx[0] = ld1q(x, xi_off);
        xi_off += 4;

        summ = mul_add_lane(summ, yy[0], vget_low_f32(xx[0]), 0);
        yext[0] = vextq_f32(yy[0], yy[1], 1);
        summ = mul_add_lane(summ, yext[0], vget_low_f32(xx[0]), 1);
        yext[1] = vextq_f32(yy[0], yy[1], 2);
        summ = mul_add_lane(summ, yext[1], vget_high_f32(xx[0]), 0);
        yext[2] = vextq_f32(yy[0], yy[1], 3);
        summ = mul_add_lane(summ, yext[2], vget_high_f32(xx[0]), 1);

        yy[0] = yy[1];
        remaining -= 4;
    }

    // Scalar tail (C: while (--len > 0) { ... } then final element)
    while remaining > 1 {
        remaining -= 1;
        let xx_2 = vdup_n_f32(x[xi_off]);
        xi_off += 1;
        summ = mul_add_lane(summ, yy[0], xx_2, 0);
        yi += 1;
        yy[0] = ld1q(y, yi);
    }

    // Final element
    let xx_2 = vdup_n_f32(x[xi_off]);
    summ = mul_add_lane(summ, yy[0], xx_2, 0);

    st1q(sum, 0, summ);
}

/// NEON implementation of `inner_prods`.
// Upstream C: celt/arm/pitch_neon_intr.c:celt_inner_prod_neon
// Upstream C: celt/arm/pitch_neon_intr.c:dual_inner_prod_neon
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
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
            *sum = mul_add(*sum, ld1q(&x[i], 0), ld1q(&y[i], 0));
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
// Upstream C: celt/arm/celt_neon_intr.c:celt_pitch_xcorr_float_neon
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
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

/// Converts samples to 16 bits.
///
/// The scalar form rounds ties differently, so the blocks are as long as C's.
// Upstream C: celt/arm/celt_neon_intr.c:celt_float2int16_neon
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(crate) fn float2int16_blocks_neon(input: &[[f32; 16]], output: &mut [[i16; 16]]) {
    let convert = |x: float32x4_t| vqmovn_s32(scale_to_i32(x));
    for (x, y) in input.iter().zip(output) {
        let y0 = vcombine_s16(convert(ld1q(x, 0)), convert(ld1q(x, 4)));
        let y8 = vcombine_s16(convert(ld1q(x, 8)), convert(ld1q(x, 12)));
        st1q_s16(y, 0, y0);
        st1q_s16(y, 8, y8);
    }
}

/// Limits samples to `[-2, 2]`, and searches them for peaks first.
///
/// Subnormal samples become zero if a sample is outside of `[-2, 2]`, as in C. If a sample is NaN,
/// the function returns `None` and changes nothing.
// Upstream C: celt/arm/celt_neon_intr.c:opus_limit2_checkwithin1_neon
#[cfg(target_arch = "arm")]
#[target_feature(enable = "neon,v7")]
pub(crate) fn limit_blocks_and_find_peaks_neon(blocks: &mut [[f32; 16]]) -> Option<Peaks> {
    let largest = max_magnitude(blocks);
    // A NaN sample hides the peaks.
    if largest.is_nan() {
        return None;
    }
    if largest > 2.0 {
        let (min, max) = (vdupq_n_f32(-2.0), vdupq_n_f32(2.0));
        for block in blocks {
            for i in [0, 4, 8, 12] {
                let limited = vminq_f32(max, vmaxq_f32(ld1q(block, i), min));
                st1q(block, i, limited);
            }
        }
    }
    let peaks = if largest > 1.0 {
        Peaks::Found
    } else {
        Peaks::Absent
    };
    Some(peaks)
}

/// Returns the largest magnitude of the samples, or NaN if one of them is NaN.
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn max_magnitude(blocks: &[[f32; 16]]) -> f32 {
    let mut max = [vdupq_n_f32(0.0); 4];
    for block in blocks {
        for (i, max) in max.iter_mut().enumerate() {
            *max = vmaxq_f32(*max, vabsq_f32(ld1q(block, 4 * i)));
        }
    }
    let [a, b, c, d] = max;
    let max = vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d));
    let max = vpmax_f32(vget_low_f32(max), vget_high_f32(max));
    vget_lane_f32(vpmax_f32(max, max), 0)
}
