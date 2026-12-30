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

/// Computes 4 correlation values and stores them in `sum`, for the lags 0 to 3.
///
/// The scalar version adds to `sum`, and rounds after every product, because it
/// has no fused multiply-add.
// Upstream C: celt/arm/celt_neon_intr.c:xcorr_kernel_neon_float
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(crate) fn xcorr_kernel_neon(x: &[f32], y: &[f32], sum: &mut [f32; 4]) {
    assert!(!x.is_empty() && y.len() >= x.len() + 3);
    let mut summ = vdupq_n_f32(0.0);

    // A step loads 12 values of `y`. With 8 values of `x` left, only 11 are certain to exist.
    let (blocks, _) = x[..x.len() - 1].as_chunks::<8>();
    let mut yy0 = ld1q(y, 0);
    for (x, y) in blocks.iter().zip(y[4..].as_chunks::<8>().0) {
        let yy1 = ld1q(y, 0);
        let yy2 = ld1q(y, 4);
        summ = add_products_neon(summ, ld1q(x, 0), yy0, yy1);
        summ = add_products_neon(summ, ld1q(x, 4), yy1, yy2);
        yy0 = yy2;
    }
    let mut x = &x[8 * blocks.len()..];
    let mut y = &y[8 * blocks.len()..];

    // This loads 8 values of `y`. With 4 values of `x` left, only 7 are certain to exist.
    if x.len() > 4 {
        summ = add_products_neon(summ, ld1q(x, 0), yy0, ld1q(y, 4));
        x = &x[4..];
        y = &y[4..];
    }
    for (&x, y) in x.iter().zip(y.windows(4)) {
        summ = mul_add_lane(summ, ld1q(y, 0), vdup_n_f32(x), 0);
    }
    st1q(sum, 0, summ);
}

/// Adds the products of 4 values of `x` with 4 shifts of `y0` and `y1` to `sum`.
#[inline]
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn add_products_neon(
    sum: float32x4_t,
    x: float32x4_t,
    y0: float32x4_t,
    y1: float32x4_t,
) -> float32x4_t {
    let sum = mul_add_lane(sum, y0, vget_low_f32(x), 0);
    let sum = mul_add_lane(sum, vextq_f32(y0, y1, 1), vget_low_f32(x), 1);
    let sum = mul_add_lane(sum, vextq_f32(y0, y1, 2), vget_high_f32(x), 0);
    mul_add_lane(sum, vextq_f32(y0, y1, 3), vget_high_f32(x), 1)
}

/// Runs `inner_prods` with NEON.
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

/// Runs `pitch_xcorr` with NEON, 4 lags at a time.
///
/// In case the number of lags isn't a multiple of 4, [`inner_prods_neon`]
/// computes the last ones.
// Upstream C: celt/arm/celt_neon_intr.c:celt_pitch_xcorr_float_neon
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(crate) fn pitch_xcorr_neon(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
    debug_assert!(!xcorr.is_empty());
    let x = &x[..len];

    let (blocks, rest) = xcorr.as_chunks_mut::<4>();
    let y_rest = &y[4 * blocks.len()..];
    for (i, sum) in blocks.iter_mut().enumerate() {
        xcorr_kernel_neon(x, &y[4 * i..][..len + 3], sum);
    }
    for (i, sum) in rest.iter_mut().enumerate() {
        [*sum] = inner_prods_neon([(x, &y_rest[i..])], len);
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
