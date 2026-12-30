//! NEON kernels for SILK functions with scalar code on 32-bit ARM.

use core::arch::aarch64::*;

use super::neon::{ld1q_s16, ld1q_s32, st1q_s32};
use crate::silk::{
    constants::MAX_PREDICTION_POWER_GAIN,
    fixed_point::{MAX_FILTER_ORDER, clz32, fix_const, inverse32_varq, rshift_round64, smmul},
    lpc::lpc_inverse_pred_gain_scalar,
};

const QA: i32 = 24;
const A_LIMIT: i32 = fix_const!(0.99975, QA);

// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:MUL32_FRAC_Q
fn mul32_frac_q(a32: i32, b32: i32, q: i32) -> i32 {
    rshift_round64(i64::from(a32) * i64::from(b32), q) as i32
}

/// Computes inverse of LPC prediction gain, and tests if LPC coefficients are stable.
///
/// Stable means all poles within unit circle. The result is in the energy
/// domain in Q30. It is 0 for an unstable filter or too much gain.
// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:LPC_inverse_pred_gain_QA_neon
#[target_feature(enable = "neon")]
fn lpc_inverse_pred_gain_qa_neon(a_qa: &mut [i32; MAX_FILTER_ORDER], order: usize) -> i32 {
    let mut max_s32x4 = vdupq_n_s32(i32::MIN);
    let mut min_s32x4 = vdupq_n_s32(i32::MAX);
    let mut inv_gain_q30 = fix_const!(1.0, 30);

    let mut k = order - 1;
    while k > 0 {
        // Check for stability
        if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
            return 0;
        }

        // Set RC equal to negated AR coef
        let rc_q31 = -(a_qa[k] << (31 - QA));

        // rc_mult1_q30 range: [ 1 : 2^30 ]
        let rc_mult1_q30 = fix_const!(1.0, 30) - smmul(rc_q31, rc_q31);
        debug_assert!(rc_mult1_q30 > (1 << 15));
        debug_assert!(rc_mult1_q30 <= (1 << 30));

        // Update inverse gain
        inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
        debug_assert!(inv_gain_q30 >= 0);
        debug_assert!(inv_gain_q30 <= (1 << 30));
        if inv_gain_q30 < fix_const!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
            return 0;
        }

        // rc_mult2 range: [ 2^30 : i32::MAX ]
        let mult2_q = 32 - clz32(rc_mult1_q30.abs());
        let rc_mult2 = inverse32_varq(rc_mult1_q30, mult2_q + 30);

        // NEON: Update AR coefficients 4 at a time
        let rc_q31_s32x2 = vdup_n_s32(rc_q31);
        let mult2_q_s64x2 = vdupq_n_s64(-i64::from(mult2_q));
        let rc_mult2_s32x2 = vdup_n_s32(rc_mult2);

        let half = (k + 1) >> 1;
        let mut n = 0usize;
        while n + 4 <= half {
            // Load forward and backward elements
            let tmp1_s32x4 = ld1q_s32(a_qa, n);
            let tmp2_raw = ld1q_s32(a_qa, k - n - 4);
            // Reverse tmp2: vrev64q reverses within 64-bit halves, then swap halves
            let tmp2_s32x4 = vcombine_s32(
                vget_high_s32(vrev64q_s32(tmp2_raw)),
                vget_low_s32(vrev64q_s32(tmp2_raw)),
            );

            // vqrdmulhq_lane_s32: saturating rounding doubling multiply high
            // Equivalent to mul32_frac_q(x, rc_q31, 31)
            let t0_s32x4 = vqrdmulhq_lane_s32::<0>(tmp2_s32x4, rc_q31_s32x2);
            let t1_s32x4 = vqrdmulhq_lane_s32::<0>(tmp1_s32x4, rc_q31_s32x2);
            let t_qa0_s32x4 = vqsubq_s32(tmp1_s32x4, t0_s32x4);
            let t_qa1_s32x4 = vqsubq_s32(tmp2_s32x4, t1_s32x4);

            // Widening multiply and variable shift right (rounding)
            let t0_s64x2 = vmull_s32(vget_low_s32(t_qa0_s32x4), rc_mult2_s32x2);
            let t1_s64x2 = vmull_s32(vget_high_s32(t_qa0_s32x4), rc_mult2_s32x2);
            let t2_s64x2 = vmull_s32(vget_low_s32(t_qa1_s32x4), rc_mult2_s32x2);
            let t3_s64x2 = vmull_s32(vget_high_s32(t_qa1_s32x4), rc_mult2_s32x2);

            let t0_s64x2 = vrshlq_s64(t0_s64x2, mult2_q_s64x2);
            let t1_s64x2 = vrshlq_s64(t1_s64x2, mult2_q_s64x2);
            let t2_s64x2 = vrshlq_s64(t2_s64x2, mult2_q_s64x2);
            let t3_s64x2 = vrshlq_s64(t3_s64x2, mult2_q_s64x2);

            // Narrow to i32 for result
            let r0_s32x4 = vcombine_s32(vmovn_s64(t0_s64x2), vmovn_s64(t1_s64x2));
            let r1_s32x4 = vcombine_s32(vmovn_s64(t2_s64x2), vmovn_s64(t3_s64x2));

            // NEON has no 64-bit minimum. `mult2_q` is at least 1, so bits 62 and 63 are equal, and
            // a value fits into 32 bits if the narrowing shift by 31 gives 0 or -1.
            let s0_s32x4 = vcombine_s32(vshrn_n_s64(t0_s64x2, 31), vshrn_n_s64(t1_s64x2, 31));
            let s1_s32x4 = vcombine_s32(vshrn_n_s64(t2_s64x2, 31), vshrn_n_s64(t3_s64x2, 31));
            max_s32x4 = vmaxq_s32(max_s32x4, s0_s32x4);
            min_s32x4 = vminq_s32(min_s32x4, s0_s32x4);
            max_s32x4 = vmaxq_s32(max_s32x4, s1_s32x4);
            min_s32x4 = vminq_s32(min_s32x4, s1_s32x4);

            // Store results: r1 reversed back
            let r1_rev = vrev64q_s32(r1_s32x4);
            let r1_final = vcombine_s32(vget_high_s32(r1_rev), vget_low_s32(r1_rev));
            st1q_s32(a_qa, n, r0_s32x4);
            st1q_s32(a_qa, k - n - 4, r1_final);

            n += 4;
        }

        // Scalar tail for remaining elements
        while n < half {
            let tmp1 = a_qa[n];
            let tmp2 = a_qa[k - n - 1];
            let tmp64 = rshift_round64(
                i64::from(tmp1.saturating_sub(mul32_frac_q(tmp2, rc_q31, 31)))
                    * i64::from(rc_mult2),
                mult2_q,
            );
            if tmp64 > i64::from(i32::MAX) || tmp64 < i64::from(i32::MIN) {
                return 0;
            }
            a_qa[n] = tmp64 as i32;
            let tmp64 = rshift_round64(
                i64::from(tmp2.saturating_sub(mul32_frac_q(tmp1, rc_q31, 31)))
                    * i64::from(rc_mult2),
                mult2_q,
            );
            if tmp64 > i64::from(i32::MAX) || tmp64 < i64::from(i32::MIN) {
                return 0;
            }
            a_qa[k - n - 1] = tmp64 as i32;
            n += 1;
        }
        k -= 1;
    }

    // Check for stability
    if a_qa[0] > A_LIMIT || a_qa[0] < -A_LIMIT {
        return 0;
    }

    // Check NEON overflow detection results
    let max_s32x2 = vmax_s32(vget_low_s32(max_s32x4), vget_high_s32(max_s32x4));
    let min_s32x2 = vmin_s32(vget_low_s32(min_s32x4), vget_high_s32(min_s32x4));
    let max_s32x2 = vmax_s32(
        max_s32x2,
        vreinterpret_s32_s64(vshr_n_s64::<32>(vreinterpret_s64_s32(max_s32x2))),
    );
    let min_s32x2 = vmin_s32(
        min_s32x2,
        vreinterpret_s32_s64(vshr_n_s64::<32>(vreinterpret_s64_s32(min_s32x2))),
    );
    let max_val = vget_lane_s32::<0>(max_s32x2);
    let min_val = vget_lane_s32::<0>(min_s32x2);
    if max_val > 0 || min_val < -1 {
        return 0;
    }

    // Set RC equal to negated AR coef
    let rc_q31 = -(a_qa[0] << (31 - QA));

    // Range: [ 1 : 2^30 ]
    let rc_mult1_q30 = fix_const!(1.0, 30) - smmul(rc_q31, rc_q31);

    // Update inverse gain
    inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
    debug_assert!(inv_gain_q30 >= 0);
    debug_assert!(inv_gain_q30 <= (1 << 30));
    if inv_gain_q30 < fix_const!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
        0
    } else {
        inv_gain_q30
    }
}

/// Returns the inverse prediction gain in the energy domain in Q30, for input in Q12.
///
/// This is the NEON version of [`lpc_inverse_pred_gain_scalar`]. It uses the
/// scalar function for an odd order.
// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:silk_LPC_inverse_pred_gain_neon
#[target_feature(enable = "neon")]
#[must_use]
pub(crate) fn lpc_inverse_pred_gain_neon(a_q12: &[i16]) -> i32 {
    let order = a_q12.len();

    if MAX_FILTER_ORDER != 24 || (order & 1) != 0 {
        return lpc_inverse_pred_gain_scalar(a_q12);
    }

    // The widening loop below stores whole groups of 8 into atmp_qa.
    assert!(order <= MAX_FILTER_ORDER);
    let mut atmp_qa = [0i32; MAX_FILTER_ORDER];

    // Use NEON to widen a_q12 from i16 to i32 and shift left by (QA - 12) = 12
    // Also compute DC response (sum of all a_q12)
    let groups_of_8 = order / 8;
    let leftover = order & 7;
    let mut dc_acc = vdupq_n_s32(0);

    for (src, dst) in a_q12.chunks_exact(8).zip(atmp_qa.chunks_exact_mut(8)) {
        let t = ld1q_s16(src, 0);
        dc_acc = vpadalq_s16(dc_acc, t);
        st1q_s32(dst, 0, vshll_n_s16::<12>(vget_low_s16(t)));
        st1q_s32(dst, 4, vshll_n_s16::<12>(vget_high_s16(t)));
    }

    // Horizontal sum of dc_acc
    let dc_pair = vpadd_s32(vget_low_s32(dc_acc), vget_high_s32(dc_acc));
    let dc_s64 = vpaddl_s32(dc_pair);
    let mut dc_resp = vget_lane_s32::<0>(vreinterpret_s32_s64(dc_s64));

    // Handle leftover elements scalar
    let base = groups_of_8 * 8;
    for _i in 0..leftover {
        dc_resp += i32::from(a_q12[base + _i]);
        atmp_qa[base + _i] = i32::from(a_q12[base + _i]) << (QA - 12);
    }

    if dc_resp >= 4096 {
        0
    } else {
        lpc_inverse_pred_gain_qa_neon(&mut atmp_qa, order)
    }
}
