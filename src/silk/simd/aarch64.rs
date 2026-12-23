//! aarch64 NEON SIMD implementations for SILK functions.
//!
//! NEON is always available on aarch64, so these are selected at compile time.

use core::arch::aarch64::*;
use std::array;

use crate::silk::{
    constants::{
        DECISION_DELAY, HARM_SHAPE_FIR_TAPS, LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER,
        MAX_PREDICTION_POWER_GAIN, MAX_SHAPE_LPC_ORDER, MAX_SUB_FRAME_LENGTH, NSQ_LPC_BUF_LENGTH,
        QUANT_LEVEL_ADJUST_Q10, TYPE_VOICED,
    },
    fixed_point::{
        RAND_INCREMENT, RAND_MULTIPLIER, SILK_FIX_CONST, SILK_MAX_ORDER_LPC, silk_clz32,
        silk_div32_varq, silk_inverse32_varq, silk_rshift_round64, silk_smlawb, silk_smmul,
        silk_smulwb, silk_smulww,
    },
    indices::{SILK_QUANTIZATION_OFFSETS_Q10, SideInfoIndices},
    lpc::{silk_lpc_analysis_filter, silk_lpc_inverse_pred_gain_c},
    nsq::{NsqConfig, silk_nsq_noise_shape_feedback_loop_c, silk_nsq_state},
};

/// Loads `v[i..i + 4]`.
#[inline(always)]
fn ld1q_s32(v: &[i32], i: usize) -> int32x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 values the load reads.
    unsafe { vld1q_s32(v.as_ptr()) }
}

/// Loads `v[i..i + 2]`.
#[inline(always)]
fn ld1_s32(v: &[i32], i: usize) -> int32x2_t {
    let v = &v[i..i + 2];
    // SAFETY: `v` holds the 2 values the load reads.
    unsafe { vld1_s32(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[inline(always)]
fn st1q_s32(v: &mut [i32], i: usize, a: int32x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 values the store writes.
    unsafe { vst1q_s32(v.as_mut_ptr(), a) }
}

/// Loads `v[i..i + 8]`.
#[inline(always)]
fn ld1q_s16(v: &[i16], i: usize) -> int16x8_t {
    let v = &v[i..i + 8];
    // SAFETY: `v` holds the 8 values the load reads.
    unsafe { vld1q_s16(v.as_ptr()) }
}

/// Loads `v[i..i + 4]`.
#[inline(always)]
fn ld1_s16(v: &[i16], i: usize) -> int16x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 values the load reads.
    unsafe { vld1_s16(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[inline(always)]
fn st1_s16(v: &mut [i16], i: usize, a: int16x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 values the store writes.
    unsafe { vst1_s16(v.as_mut_ptr(), a) }
}

/// Stores `a` into `v[i..i + 8]`.
#[inline(always)]
fn st1_s8(v: &mut [i8], i: usize, a: int8x8_t) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 values the store writes.
    unsafe { vst1_s8(v.as_mut_ptr(), a) }
}

/// NEON implementation of `silk_noise_shape_quantizer_short_prediction`.
/// Port of `silk/arm/NSQ_neon.h`.
///
/// Upstream C: silk/arm/NSQ_neon.c:silk_noise_shape_quantizer_short_prediction_neon
#[target_feature(enable = "neon")]
#[must_use]
pub(crate) fn silk_noise_shape_quantizer_short_prediction_neon(
    buf32: &[i32],
    coef16: &[i16],
    order: i32,
) -> i32 {
    let b = buf32.len();
    // The loads below read buf32[b - order..b] and coef16[..order].
    assert!((order == 10 || order == 16) && b >= order as usize && coef16.len() >= order as usize);

    let mut out: i32 = order >> 1;

    // Process elements in groups of 4 using NEON
    // buf32 is indexed backwards from end, coef16 forwards
    let mut acc = vdupq_n_s64(0);

    // Process the first 8 elements, then 8 more for order 16
    let top = &buf32[b - 8..];
    let coef_top = &coef16[..8];
    acc = neon_smlawb_rev4(acc, ld1q_s32(top, 4), ld1_s16(coef_top, 0));
    acc = neon_smlawb_rev4(acc, ld1q_s32(top, 0), ld1_s16(coef_top, 4));
    if order == 16 {
        let low = &buf32[b - 16..b - 8];
        let coef_low = &coef16[8..16];
        acc = neon_smlawb_rev4(acc, ld1q_s32(low, 4), ld1_s16(coef_low, 0));
        acc = neon_smlawb_rev4(acc, ld1q_s32(low, 0), ld1_s16(coef_low, 4));
    }

    // Horizontal sum of i64 accumulator
    out += (vgetq_lane_s64(acc, 0) + vgetq_lane_s64(acc, 1)) as i32;

    // For order 10, handle remaining 2 elements scalar
    if order == 10 {
        out = (i64::from(out) + ((i64::from(buf32[b - 9]) * i64::from(coef16[8])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf32[b - 10]) * i64::from(coef16[9])) >> 16)) as i32;
    }

    out
}

/// Adds `(buf[_i] * c16[3 - _i]) >> 16` for the 4 lanes into the 64-bit lanes of `acc`.
#[target_feature(enable = "neon")]
#[inline]
fn neon_smlawb_rev4(acc: int64x2_t, buf: int32x4_t, c16: int16x4_t) -> int64x2_t {
    // The scalar code pairs buf32[b-1-j] with coef16[j], so the coefficients are reversed.
    let coef_fwd = vmovl_s16(c16);
    // Reverse 4 x i32: vrev64q reverses within 64-bit halves, then swap halves
    let coef = vextq_s32(vrev64q_s32(coef_fwd), vrev64q_s32(coef_fwd), 2);

    // Use widening multiply: i32 * i32 -> i64, then >> 16
    let prod_lo = vmull_s32(vget_low_s32(buf), vget_low_s32(coef));
    let prod_hi = vmull_s32(vget_high_s32(buf), vget_high_s32(coef));

    // Shift right by 16 and accumulate
    let acc = vaddq_s64(acc, vshrq_n_s64(prod_lo, 16));
    vaddq_s64(acc, vshrq_n_s64(prod_hi, 16))
}

/// NEON implementation of `silk_nsq_noise_shape_feedback_loop`.
/// Port of `silk/arm/NSQ_neon.c:silk_nsq_noise_shape_feedback_loop_neon`.
///
/// Only handles order == 8 with NEON. Other orders fall through to scalar.
/// NOTE: This is intentionally NOT bit-exact with the scalar c version. As
/// the c code comments: "we do not drop the lower 16 bits of each multiply,
/// but wait until the end to truncate precision". This is encoder-only and
/// does not affect decoder output.
///
/// Upstream C: silk/arm/NSQ_neon.c:silk_NSQ_noise_shape_feedback_loop_neon
#[target_feature(enable = "neon")]
pub(crate) fn silk_nsq_noise_shape_feedback_loop_neon(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: i32,
) -> i32 {
    if order == 8 {
        // This branch loads and stores data1[..8] and loads coef[..8].
        assert!(data1.len() >= 8 && coef.len() >= 8);
        // a00 = [data0, data0, data0, data0]
        let a00 = vdupq_n_s32(data0);
        // a01 = [data1[0], data1[1], data1[2], data1[3]]
        let a01 = ld1q_s32(data1, 0);

        // a0 = [data0, data1[0], data1[1], data1[2]] (insert data0 as first element)
        let a0 = vextq_s32(a00, a01, 3);
        // a1 = [data1[3], data1[4], data1[5], data1[6]]
        let a1 = ld1q_s32(data1, 3);

        // Load and widen coefficients from i16 to i32
        let coef16 = ld1q_s16(coef, 0);
        let coef0 = vmovl_s16(vget_low_s16(coef16));
        let coef1 = vmovl_s16(vget_high_s16(coef16));

        // Widening multiply and accumulate: i32 * i32 -> i64
        let b0 = vmull_s32(vget_low_s32(a0), vget_low_s32(coef0));
        let b1 = vmlal_s32(b0, vget_high_s32(a0), vget_high_s32(coef0));
        let b2 = vmlal_s32(b1, vget_low_s32(a1), vget_low_s32(coef1));
        let b3 = vmlal_s32(b2, vget_high_s32(a1), vget_high_s32(coef1));

        // Horizontal sum of i64, then round-shift right by 15
        let c = vadd_s64(vget_low_s64(b3), vget_high_s64(b3));
        let c_shifted = vrshr_n_s64::<15>(c);
        let d = vreinterpret_s32_s64(c_shifted);

        let out = vget_lane_s32::<0>(d);

        // Shift data1: store a0 and a1 back
        st1q_s32(data1, 0, a0);
        st1q_s32(data1, 4, a1);

        return out;
    }

    // Fall through to scalar for other orders
    silk_nsq_noise_shape_feedback_loop_c(data0, data1, coef, order)
}

const QA: i32 = 24;
const A_LIMIT: i32 = SILK_FIX_CONST!(0.99975, QA);

/// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:MUL32_FRAC_Q
fn mul32_frac_q(a32: i32, b32: i32, q: i32) -> i32 {
    silk_rshift_round64(i64::from(a32) * i64::from(b32), q) as i32
}

/// NEON-accelerated inner function for LPC inverse prediction gain.
/// Port of `silk/arm/LPC_inv_pred_gain_neon_intr.c:lpc_inverse_pred_gain_qa_neon`.
///
/// The NEON version processes 4 AR coefficients at a time and uses a clever
/// overflow detection scheme based on narrowing shifts.
///
/// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:LPC_inverse_pred_gain_QA_neon
#[target_feature(enable = "neon")]
fn lpc_inverse_pred_gain_qa_neon(a_qa: &mut [i32; SILK_MAX_ORDER_LPC], order: usize) -> i32 {
    let mut max_s32x4 = vdupq_n_s32(i32::MIN);
    let mut min_s32x4 = vdupq_n_s32(i32::MAX);
    let mut inv_gain_q30 = SILK_FIX_CONST!(1.0, 30);

    let mut k = order - 1;
    while k > 0 {
        // Check for stability
        if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
            return 0;
        }

        // Set RC equal to negated AR coef
        let rc_q31 = -(a_qa[k] << (31 - QA));

        // rc_mult1_q30 range: [ 1 : 2^30 ]
        let rc_mult1_q30 = SILK_FIX_CONST!(1.0, 30) - silk_smmul(rc_q31, rc_q31);
        debug_assert!(rc_mult1_q30 > (1 << 15));
        debug_assert!(rc_mult1_q30 <= (1 << 30));

        // Update inverse gain
        inv_gain_q30 = silk_smmul(inv_gain_q30, rc_mult1_q30) << 2;
        debug_assert!(inv_gain_q30 >= 0);
        debug_assert!(inv_gain_q30 <= (1 << 30));
        if inv_gain_q30 < SILK_FIX_CONST!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
            return 0;
        }

        // rc_mult2 range: [ 2^30 : i32::MAX ]
        let mult2_q = 32 - silk_clz32(rc_mult1_q30.abs());
        let rc_mult2 = silk_inverse32_varq(rc_mult1_q30, mult2_q + 30);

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

            // Overflow detection: narrowing shift right by 31
            // If tmp64 fits in 32 bits, then (tmp64 << 1) >> 32 is 0 or -1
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
            let tmp64 = silk_rshift_round64(
                i64::from(tmp1.saturating_sub(mul32_frac_q(tmp2, rc_q31, 31)))
                    * i64::from(rc_mult2),
                mult2_q,
            );
            if tmp64 > i64::from(i32::MAX) || tmp64 < i64::from(i32::MIN) {
                return 0;
            }
            a_qa[n] = tmp64 as i32;
            let tmp64 = silk_rshift_round64(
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
    let rc_mult1_q30 = SILK_FIX_CONST!(1.0, 30) - silk_smmul(rc_q31, rc_q31);

    // Update inverse gain
    inv_gain_q30 = silk_smmul(inv_gain_q30, rc_mult1_q30) << 2;
    debug_assert!(inv_gain_q30 >= 0);
    debug_assert!(inv_gain_q30 <= (1 << 30));
    if inv_gain_q30 < SILK_FIX_CONST!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
        0
    } else {
        inv_gain_q30
    }
}

/// NEON implementation of `silk_lpc_inverse_pred_gain`.
/// Port of `silk/arm/LPC_inv_pred_gain_neon_intr.c:silk_lpc_inverse_pred_gain_neon`.
///
/// Uses NEON widening shifts for Q12→QA conversion and NEON pairwise adds
/// for DC response accumulation.
///
/// Upstream C: silk/arm/LPC_inv_pred_gain_neon_intr.c:silk_LPC_inverse_pred_gain_neon
#[target_feature(enable = "neon")]
#[must_use]
pub(crate) fn silk_lpc_inverse_pred_gain_neon(a_q12: &[i16]) -> i32 {
    let order = a_q12.len();

    if SILK_MAX_ORDER_LPC != 24 || (order & 1) != 0 {
        return silk_lpc_inverse_pred_gain_c(a_q12);
    }

    // The widening loop below stores whole groups of 8 into atmp_qa.
    assert!(order <= SILK_MAX_ORDER_LPC);
    let mut atmp_qa = [0i32; SILK_MAX_ORDER_LPC];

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

// ---------------------------------------------------------------------------
// NEON nsq del_dec — Structure-of-Arrays (SoA) delayed decision quantizer
// Port of silk/arm/NSQ_del_dec_neon_intr.c
// ---------------------------------------------------------------------------

/// Maximum number of delayed-decision states that the NEON path supports.
const NEON_MAX_DEL_DEC_STATES: usize = 4;

/// SoA delayed-decision state for up to 4 states processed in parallel via NEON.
/// Each `[i32; 4]` holds one value per state and is loaded/stored as `int32x4_t`.
///
/// Upstream C: silk/arm/NSQ_del_dec_neon_intr.c:NSQ_del_decs_struct
#[derive(Clone, derive_more::Debug)]
#[repr(C, align(16))]
struct NeonDelDecStates {
    #[debug(skip)]
    s_lpc_q14: [[i32; NEON_MAX_DEL_DEC_STATES]; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    #[debug(skip)]
    rand_state: [[i32; NEON_MAX_DEL_DEC_STATES]; DECISION_DELAY as usize],
    #[debug(skip)]
    q_q10: [[i32; NEON_MAX_DEL_DEC_STATES]; DECISION_DELAY as usize],
    #[debug(skip)]
    xq_q14: [[i32; NEON_MAX_DEL_DEC_STATES]; DECISION_DELAY as usize],
    #[debug(skip)]
    pred_q15: [[i32; NEON_MAX_DEL_DEC_STATES]; DECISION_DELAY as usize],
    #[debug(skip)]
    shape_q14: [[i32; NEON_MAX_DEL_DEC_STATES]; DECISION_DELAY as usize],
    #[debug(skip)]
    s_ar2_q14: [[i32; NEON_MAX_DEL_DEC_STATES]; MAX_SHAPE_LPC_ORDER as usize],
    lf_ar_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    diff_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    seed: [i32; NEON_MAX_DEL_DEC_STATES],
    seed_init: [i32; NEON_MAX_DEL_DEC_STATES],
    rd_q10: [i32; NEON_MAX_DEL_DEC_STATES],
    /// For each state, the lane its history has in every delayed sample.
    ///
    /// The delayed samples stay in place when a state is replaced, and only these change.
    #[debug(skip)]
    origins: [[u8; DECISION_DELAY as usize]; NEON_MAX_DEL_DEC_STATES],
}

impl NeonDelDecStates {
    fn new_zeroed() -> Self {
        let zero = [0; NEON_MAX_DEL_DEC_STATES];
        Self {
            s_lpc_q14: [zero; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
            rand_state: [zero; DECISION_DELAY as usize],
            q_q10: [zero; DECISION_DELAY as usize],
            xq_q14: [zero; DECISION_DELAY as usize],
            pred_q15: [zero; DECISION_DELAY as usize],
            shape_q14: [zero; DECISION_DELAY as usize],
            s_ar2_q14: [zero; MAX_SHAPE_LPC_ORDER as usize],
            lf_ar_q14: zero,
            diff_q14: zero,
            seed: zero,
            seed_init: zero,
            rd_q10: zero,
            origins: [0, 1, 2, 3].map(|lane| [lane; DECISION_DELAY as usize]),
        }
    }
}

/// Per-sample candidate state for quantization decisions.
///
/// Upstream C: silk/arm/NSQ_del_dec_neon_intr.c:NSQ_samples_struct
#[derive(Copy, Clone, Debug, Default)]
#[repr(C, align(16))]
struct NeonSampleState {
    q_q10: [i32; NEON_MAX_DEL_DEC_STATES],
    rd_q10: [i32; NEON_MAX_DEL_DEC_STATES],
    xq_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    lf_ar_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    diff_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    s_ltp_shp_q14: [i32; NEON_MAX_DEL_DEC_STATES],
    lpc_exc_q14: [i32; NEON_MAX_DEL_DEC_STATES],
}

/// Helper: saturating round-shift for xq output: silk_rshift_round + silk_sat16
#[inline]
fn neon_rshift_round_sat16(val: i32, shift: i32) -> i16 {
    let rounded = if shift == 1 {
        (val >> 1) + (val & 1)
    } else {
        ((val >> (shift - 1)) + 1) >> 1
    };
    if rounded > i32::from(i16::MAX) {
        i16::MAX
    } else if rounded < i32::from(i16::MIN) {
        i16::MIN
    } else {
        rounded as i16
    }
}

/// SMLAWB on NEON vectors: out + vqdmulhq_lane_s32(in, coef, 0)
#[target_feature(enable = "neon")]
#[inline]
fn neon_smlawb_lane0(
    out_s32x4: int32x4_t,
    in_s32x4: int32x4_t,
    coef_s32x2: int32x2_t,
) -> int32x4_t {
    vaddq_s32(out_s32x4, vqdmulhq_lane_s32::<0>(in_s32x4, coef_s32x2))
}

#[target_feature(enable = "neon")]
#[inline]
fn neon_smlawb_lane1(
    out_s32x4: int32x4_t,
    in_s32x4: int32x4_t,
    coef_s32x2: int32x2_t,
) -> int32x4_t {
    vaddq_s32(out_s32x4, vqdmulhq_lane_s32::<1>(in_s32x4, coef_s32x2))
}

/// Create arch-specific coefficients for short-term prediction (reversed, widened to i32 << 15).
#[target_feature(enable = "neon")]
fn neon_short_prediction_create_arch_coef(
    out: &mut [i32; MAX_LPC_ORDER],
    coefs: &[i16],
    order: i32,
) {
    // The loads below read coefs[..order].
    assert!((order == 10 || order == 16) && coefs.len() >= order as usize);

    let t_s16x8 = ld1q_s16(coefs, 0);
    let t_s16x8 = vrev64q_s16(t_s16x8);
    let t2 = vshll_n_s16::<15>(vget_high_s16(t_s16x8));
    let t3 = vshll_n_s16::<15>(vget_low_s16(t_s16x8));

    let (t0, t1);
    if order == 16 {
        let t_s16x8b = ld1q_s16(coefs, 8);
        let t_s16x8b = vrev64q_s16(t_s16x8b);
        t0 = vshll_n_s16::<15>(vget_high_s16(t_s16x8b));
        t1 = vshll_n_s16::<15>(vget_low_s16(t_s16x8b));
    } else {
        let zero = vdupq_n_s32(0);
        let t_s16x4 = ld1_s16(coefs, 6);
        let t_s16x4 = vrev64_s16(t_s16x4);
        let tmp = vshll_n_s16::<15>(t_s16x4);
        t1 = vcombine_s32(vget_low_s32(zero), vget_low_s32(tmp));
        t0 = zero;
    }

    st1q_s32(out, 0, t0);
    st1q_s32(out, 4, t1);
    st1q_s32(out, 8, t2);
    st1q_s32(out, 12, t3);
}

/// NEON short-term prediction for the SoA del_dec quantizer.
#[target_feature(enable = "neon")]
#[inline]
fn neon_short_prediction_local(
    buf32: &[[i32; NEON_MAX_DEL_DEC_STATES]],
    a_q12_arch: &[i32; MAX_LPC_ORDER],
    order: i32,
) -> int32x4_t {
    let buf32 = &buf32[..MAX_LPC_ORDER];
    let a0 = ld1q_s32(a_q12_arch, 0);
    let a1 = ld1q_s32(a_q12_arch, 4);
    let a2 = ld1q_s32(a_q12_arch, 8);
    let a3 = ld1q_s32(a_q12_arch, 12);

    let mut pred = vdupq_n_s32(order >> 1);

    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[0], 0), vget_low_s32(a0));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[1], 0), vget_low_s32(a0));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[2], 0), vget_high_s32(a0));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[3], 0), vget_high_s32(a0));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[4], 0), vget_low_s32(a1));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[5], 0), vget_low_s32(a1));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[6], 0), vget_high_s32(a1));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[7], 0), vget_high_s32(a1));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[8], 0), vget_low_s32(a2));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[9], 0), vget_low_s32(a2));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[10], 0), vget_high_s32(a2));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[11], 0), vget_high_s32(a2));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[12], 0), vget_low_s32(a3));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[13], 0), vget_low_s32(a3));
    pred = neon_smlawb_lane0(pred, ld1q_s32(&buf32[14], 0), vget_high_s32(a3));
    pred = neon_smlawb_lane1(pred, ld1q_s32(&buf32[15], 0), vget_high_s32(a3));

    pred
}

/// SMULWB for 8 i16 elements producing 8 i32 results.
#[target_feature(enable = "neon")]
#[inline]
fn neon_smulwb_8(a: &[i16], b: int32x2_t, o: &mut [i32]) {
    let a_s16x8 = ld1q_s16(a, 0);
    let o0 = vqdmulhq_lane_s32::<0>(vshll_n_s16::<15>(vget_low_s16(a_s16x8)), b);
    let o1 = vqdmulhq_lane_s32::<0>(vshll_n_s16::<15>(vget_high_s16(a_s16x8)), b);
    st1q_s32(o, 0, o0);
    st1q_s32(o, 4, o1);
}

/// SMULWW with small b (|b| < 65536) applied to 4 elements in-place.
#[target_feature(enable = "neon")]
#[inline]
fn neon_smulww_small_4(a: &mut [i32; 4], b: int32x2_t) {
    let v = ld1q_s32(a, 0);
    st1q_s32(a, 0, vqdmulhq_lane_s32::<0>(v, b));
}

/// SMULWW with small b applied to 8 elements in-place.
#[target_feature(enable = "neon")]
#[inline]
fn neon_smulww_small_8(a: &mut [i32], b: int32x2_t) {
    let v0 = ld1q_s32(a, 0);
    let v1 = ld1q_s32(a, 4);
    st1q_s32(a, 0, vqdmulhq_lane_s32::<0>(v0, b));
    st1q_s32(a, 4, vqdmulhq_lane_s32::<0>(v1, b));
}

/// Full SMULWW applied to 4 elements in-place (for large b values).
/// b lane 0 = (gain & 0xFFFF) << 15, lane 1 = gain >> 16
#[target_feature(enable = "neon")]
#[inline]
fn neon_smulww_4(a: &mut [i32; 4], b: int32x2_t) {
    let v = ld1q_s32(a, 0);
    let mut o = vqdmulhq_lane_s32::<0>(v, b);
    o = vmlaq_lane_s32::<1>(o, v, b);
    st1q_s32(a, 0, o);
}

/// Full SMULWW applied to 8 elements in-place.
#[target_feature(enable = "neon")]
#[inline]
fn neon_smulww_8(a: &mut [i32], b: int32x2_t) {
    let v0 = ld1q_s32(a, 0);
    let v1 = ld1q_s32(a, 4);
    let mut o0 = vqdmulhq_lane_s32::<0>(v0, b);
    let mut o1 = vqdmulhq_lane_s32::<0>(v1, b);
    o0 = vmlaq_lane_s32::<1>(o0, v0, b);
    o1 = vmlaq_lane_s32::<1>(o1, v1, b);
    st1q_s32(a, 0, o0);
    st1q_s32(a, 4, o1);
}

/// SMULWW loop: compute o[_i] = silk_smulww(a[_i], b) using NEON.
#[target_feature(enable = "neon")]
fn neon_smulww_loop(a: &[i16], b: i32, o: &mut [i32]) {
    let b_v = vdup_n_s32(b);
    let mut a8 = a.chunks_exact(8);
    let mut o8 = o[..a.len()].chunks_exact_mut(8);
    for (a, o) in a8.by_ref().zip(o8.by_ref()) {
        neon_smulwb_8(a, b_v, o);
    }
    for (&a, o) in a8.remainder().iter().zip(o8.into_remainder()) {
        *o = silk_smulww(i32::from(a), b);
    }
}

/// Copy winner state data to output buffers (8 samples at a time).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn neon_copy_winner_kernel(
    dd: &NeonDelDecStates,
    offset: i32,
    last_idx: usize,
    winner: usize,
    gain_lo: int32x2_t,
    gain_hi: int32x2_t,
    shift: int32x4_t,
    mut t0: int32x4_t,
    mut t1: int32x4_t,
    pulses: &mut [i8],
    p_off: usize,
    xq_off: usize,
    nsq: &mut silk_nsq_state,
) {
    let origins = &dd.origins[winner];
    // Load q_q10 from winner state
    t0 = vsetq_lane_s32::<0>(dd.q_q10[last_idx][origins[last_idx] as usize], t0);
    t0 = vsetq_lane_s32::<1>(dd.q_q10[last_idx - 1][origins[last_idx - 1] as usize], t0);
    t0 = vsetq_lane_s32::<2>(dd.q_q10[last_idx - 2][origins[last_idx - 2] as usize], t0);
    t0 = vsetq_lane_s32::<3>(dd.q_q10[last_idx - 3][origins[last_idx - 3] as usize], t0);
    t1 = vsetq_lane_s32::<0>(dd.q_q10[last_idx - 4][origins[last_idx - 4] as usize], t1);
    t1 = vsetq_lane_s32::<1>(dd.q_q10[last_idx - 5][origins[last_idx - 5] as usize], t1);
    t1 = vsetq_lane_s32::<2>(dd.q_q10[last_idx - 6][origins[last_idx - 6] as usize], t1);
    t1 = vsetq_lane_s32::<3>(dd.q_q10[last_idx - 7][origins[last_idx - 7] as usize], t1);
    let t_s16x8 = vcombine_s16(vrshrn_n_s32::<10>(t0), vrshrn_n_s32::<10>(t1));
    let dst = (p_off as isize + offset as isize) as usize;
    st1_s8(pulses, dst, vmovn_s16(t_s16x8));

    // Load xq_q14, apply gain and shift
    t0 = vsetq_lane_s32::<0>(dd.xq_q14[last_idx][origins[last_idx] as usize], t0);
    t0 = vsetq_lane_s32::<1>(dd.xq_q14[last_idx - 1][origins[last_idx - 1] as usize], t0);
    t0 = vsetq_lane_s32::<2>(dd.xq_q14[last_idx - 2][origins[last_idx - 2] as usize], t0);
    t0 = vsetq_lane_s32::<3>(dd.xq_q14[last_idx - 3][origins[last_idx - 3] as usize], t0);
    t1 = vsetq_lane_s32::<0>(dd.xq_q14[last_idx - 4][origins[last_idx - 4] as usize], t1);
    t1 = vsetq_lane_s32::<1>(dd.xq_q14[last_idx - 5][origins[last_idx - 5] as usize], t1);
    t1 = vsetq_lane_s32::<2>(dd.xq_q14[last_idx - 6][origins[last_idx - 6] as usize], t1);
    t1 = vsetq_lane_s32::<3>(dd.xq_q14[last_idx - 7][origins[last_idx - 7] as usize], t1);
    let mut o0 = vqdmulhq_lane_s32::<0>(t0, gain_lo);
    let mut o1 = vqdmulhq_lane_s32::<0>(t1, gain_lo);
    o0 = vmlaq_lane_s32::<0>(o0, t0, gain_hi);
    o1 = vmlaq_lane_s32::<0>(o1, t1, gain_hi);
    o0 = vrshlq_s32(o0, shift);
    o1 = vrshlq_s32(o1, shift);
    let xdst = (xq_off as isize + offset as isize) as usize;
    st1_s16(&mut nsq.xq, xdst, vqmovn_s32(o0));
    st1_s16(&mut nsq.xq, xdst + 4, vqmovn_s32(o1));

    // Load shape_q14
    t0 = vsetq_lane_s32::<0>(dd.shape_q14[last_idx][origins[last_idx] as usize], t0);
    t0 = vsetq_lane_s32::<1>(
        dd.shape_q14[last_idx - 1][origins[last_idx - 1] as usize],
        t0,
    );
    t0 = vsetq_lane_s32::<2>(
        dd.shape_q14[last_idx - 2][origins[last_idx - 2] as usize],
        t0,
    );
    t0 = vsetq_lane_s32::<3>(
        dd.shape_q14[last_idx - 3][origins[last_idx - 3] as usize],
        t0,
    );
    t1 = vsetq_lane_s32::<0>(
        dd.shape_q14[last_idx - 4][origins[last_idx - 4] as usize],
        t1,
    );
    t1 = vsetq_lane_s32::<1>(
        dd.shape_q14[last_idx - 5][origins[last_idx - 5] as usize],
        t1,
    );
    t1 = vsetq_lane_s32::<2>(
        dd.shape_q14[last_idx - 6][origins[last_idx - 6] as usize],
        t1,
    );
    t1 = vsetq_lane_s32::<3>(
        dd.shape_q14[last_idx - 7][origins[last_idx - 7] as usize],
        t1,
    );
    let shp_base = (nsq.s_ltp_shp_buf_idx + offset) as usize;
    st1q_s32(&mut nsq.s_ltp_shp_q14, shp_base, t0);
    st1q_s32(&mut nsq.s_ltp_shp_q14, shp_base + 4, t1);
}

/// Copy winner state outputs using the vectorized kernel plus scalar tail.
#[target_feature(enable = "neon")]
fn neon_copy_winner_state(
    dd: &NeonDelDecStates,
    decision_delay: i32,
    smpl_buf_idx: i32,
    winner: usize,
    gain: i32,
    shift: i32,
    pulses: &mut [i8],
    p_off: usize,
    xq_off: usize,
    nsq: &mut silk_nsq_state,
) {
    // The vector stores below reach back decision_delay samples from p_off in pulses, from xq_off
    // in nsq.xq and from s_ltp_shp_buf_idx in nsq.s_ltp_shp_q14.
    assert!(decision_delay >= 0);
    let delay = decision_delay as usize;
    assert!(delay <= p_off && p_off <= pulses.len() && delay <= xq_off && xq_off <= nsq.xq.len());
    assert!(nsq.s_ltp_shp_buf_idx >= decision_delay);
    assert!(nsq.s_ltp_shp_buf_idx as usize <= nsq.s_ltp_shp_q14.len());
    let origins = &dd.origins[winner];
    let gain_lo = vdup_n_s32(((gain & 0x0000FFFF) as u32 as i32) << 15);
    let gain_hi = vdup_n_s32(gain >> 16);
    let shift_v = vdupq_n_s32(-shift);
    let t0 = vdupq_n_s32(0);
    let t1 = vdupq_n_s32(0);

    let mut last_idx = (smpl_buf_idx + decision_delay - 1 + DECISION_DELAY) as usize;
    if last_idx >= DECISION_DELAY as usize {
        last_idx -= DECISION_DELAY as usize;
    }
    if last_idx >= DECISION_DELAY as usize {
        last_idx -= DECISION_DELAY as usize;
    }

    let mut _i = 0i32;
    // First vectorized loop
    while _i < (decision_delay - 7) && last_idx >= 7 {
        neon_copy_winner_kernel(
            dd,
            _i - decision_delay,
            last_idx,
            winner,
            gain_lo,
            gain_hi,
            shift_v,
            t0,
            t1,
            pulses,
            p_off,
            xq_off,
            nsq,
        );
        _i += 8;
        last_idx = last_idx.wrapping_sub(8);
    }
    // Scalar tail for wrap-around
    while _i < decision_delay && last_idx < DECISION_DELAY as usize {
        let pidx = (p_off as isize + (_i - decision_delay) as isize) as usize;
        pulses[pidx] = (((dd.q_q10[last_idx][origins[last_idx] as usize] >> 9) + 1) >> 1) as i8;
        let xq_val =
            (i64::from(dd.xq_q14[last_idx][origins[last_idx] as usize]) * i64::from(gain)) >> 16;
        let xidx = (xq_off as isize + (_i - decision_delay) as isize) as usize;
        nsq.xq[xidx] = neon_rshift_round_sat16(xq_val as i32, shift);
        nsq.s_ltp_shp_q14[(nsq.s_ltp_shp_buf_idx - decision_delay + _i) as usize] =
            dd.shape_q14[last_idx][origins[last_idx] as usize];
        _i += 1;
        if last_idx == 0 {
            break;
        }
        last_idx -= 1;
    }

    // After wrap-around
    if _i < decision_delay {
        last_idx = last_idx.wrapping_add(DECISION_DELAY as usize);
        while _i < (decision_delay - 7) {
            neon_copy_winner_kernel(
                dd,
                _i - decision_delay,
                last_idx,
                winner,
                gain_lo,
                gain_hi,
                shift_v,
                t0,
                t1,
                pulses,
                p_off,
                xq_off,
                nsq,
            );
            _i += 8;
            last_idx -= 8;
        }
        while _i < decision_delay {
            let pidx = (p_off as isize + (_i - decision_delay) as isize) as usize;
            pulses[pidx] = (((dd.q_q10[last_idx][origins[last_idx] as usize] >> 9) + 1) >> 1) as i8;
            let xq_val = (i64::from(dd.xq_q14[last_idx][origins[last_idx] as usize])
                * i64::from(gain))
                >> 16;
            let xidx = (xq_off as isize + (_i - decision_delay) as isize) as usize;
            nsq.xq[xidx] = neon_rshift_round_sat16(xq_val as i32, shift);
            nsq.s_ltp_shp_q14[(nsq.s_ltp_shp_buf_idx - decision_delay + _i) as usize] =
                dd.shape_q14[last_idx][origins[last_idx] as usize];
            _i += 1;
            last_idx -= 1;
        }
    }
}

/// NEON noise shape quantizer for one subframe (del_dec variant).
/// `xq_off` is the offset into `nsq.xq` for output.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn neon_noise_shape_quantizer_del_dec(
    nsq: &mut silk_nsq_state,
    dd: &mut NeonDelDecStates,
    signal_type: i32,
    x_q10: &[i32],
    pulses: &mut [i8],
    p_off: usize,
    xq_off: usize,
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY as usize],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    lag: i32,
    harm_shape_packed: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: i32,
    subfr: i32,
    shaping_order: i32,
    predict_order: i32,
    warping_q16: i32,
    n_states: i32,
    smpl_buf_idx: &mut i32,
    decision_delay: i32,
) {
    // The pre-shift below loads all MAX_SHAPE_LPC_ORDER shaping coefficients, and the short-term
    // prediction reads 16 rows of dd.s_lpc_q14 from row i < length.
    assert!(ar_shp_q13.len() >= MAX_SHAPE_LPC_ORDER as usize);
    assert!(length >= 0 && length as usize <= MAX_SUB_FRAME_LENGTH);
    let warping_v = vdup_n_s32(((warping_q16 as u32) << 16) as i32 >> 1);
    let lf_shp_q29 = ((lf_shp_q14 as u32) << 16) as i32 >> 1;
    let mut ar_shp_q28 = [0i32; MAX_SHAPE_LPC_ORDER as usize];
    let rand_mul = vdupq_n_u32(RAND_MULTIPLIER as u32);
    let rand_inc = vdupq_n_u32(RAND_INCREMENT as u32);

    let mut ss = [NeonSampleState::default(); 2];

    let mut shp_lag_idx = (nsq.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2) as usize;
    let mut pred_lag_idx = (nsq.s_ltp_buf_idx - lag + LTP_ORDER as i32 / 2) as usize;
    let gain_q10 = gain_q16 >> 6;

    // Pre-shift ar_shp_q13 to Q28
    {
        let mut j = 0i32;
        while j < MAX_SHAPE_LPC_ORDER - 7 {
            let t = ld1q_s16(ar_shp_q13, j as usize);
            st1q_s32(
                &mut ar_shp_q28,
                j as usize,
                vshll_n_s16::<15>(vget_low_s16(t)),
            );
            st1q_s32(
                &mut ar_shp_q28,
                j as usize + 4,
                vshll_n_s16::<15>(vget_high_s16(t)),
            );
            j += 8;
        }
        while j < MAX_SHAPE_LPC_ORDER {
            ar_shp_q28[j as usize] = i32::from(ar_shp_q13[j as usize]) << 15;
            j += 1;
        }
    }

    let mut a_q12_arch = [0i32; MAX_LPC_ORDER];
    neon_short_prediction_create_arch_coef(&mut a_q12_arch, a_q12, predict_order);

    for (_i, &x_q10_i) in x_q10.iter().take(length as usize).enumerate() {
        // Long-term prediction (shared)
        let ltp_pred;
        if signal_type == TYPE_VOICED {
            let mut p = 2i32;
            p = silk_smlawb(p, s_ltp_q15[pred_lag_idx], i32::from(b_q14[0]));
            p = silk_smlawb(p, s_ltp_q15[pred_lag_idx - 1], i32::from(b_q14[1]));
            p = silk_smlawb(p, s_ltp_q15[pred_lag_idx - 2], i32::from(b_q14[2]));
            p = silk_smlawb(p, s_ltp_q15[pred_lag_idx - 3], i32::from(b_q14[3]));
            p = silk_smlawb(p, s_ltp_q15[pred_lag_idx - 4], i32::from(b_q14[4]));
            ltp_pred = ((p as u32) << 1) as i32;
            pred_lag_idx += 1;
        } else {
            ltp_pred = 0;
        }

        // Harmonic noise shaping (shared)
        let n_ltp;
        if lag > 0 {
            // Upstream's NEON quantizer adds these with `silk_ADD32`, where its other quantizers
            // saturate, and optimizing compilers evaluate the overflowing sum in 64 bits.
            let sum = i64::from(nsq.s_ltp_shp_q14[shp_lag_idx])
                + i64::from(nsq.s_ltp_shp_q14[shp_lag_idx - 2]);
            let mut v = ((sum * i64::from(harm_shape_packed as i16)) >> 16) as i32;
            v = (i64::from(v)
                + ((i64::from(nsq.s_ltp_shp_q14[shp_lag_idx - 1])
                    * (i64::from(harm_shape_packed) >> 16))
                    >> 16)) as i32;
            n_ltp = ltp_pred - ((v as u32) << 2) as i32;
            shp_lag_idx += 1;
        } else {
            n_ltp = 0;
        }

        // PRNG
        let mut seed_v = ld1q_s32(&dd.seed, 0);
        seed_v =
            vreinterpretq_s32_u32(vmlaq_u32(rand_inc, vreinterpretq_u32_s32(seed_v), rand_mul));
        st1q_s32(&mut dd.seed, 0, seed_v);

        // Short-term prediction (NEON)
        let rows = &dd.s_lpc_q14[NSQ_LPC_BUF_LENGTH - 16 + _i..];
        let mut lpc_v = neon_short_prediction_local(rows, &a_q12_arch, predict_order);
        lpc_v = vshlq_n_s32::<4>(lpc_v);

        // Noise shape feedback
        let mut tmp2_v = neon_smlawb_lane0(
            ld1q_s32(&dd.diff_q14, 0),
            ld1q_s32(&dd.s_ar2_q14[0], 0),
            warping_v,
        );
        let mut tmp1_v = vsubq_s32(ld1q_s32(&dd.s_ar2_q14[1], 0), tmp2_v);
        tmp1_v = neon_smlawb_lane0(ld1q_s32(&dd.s_ar2_q14[0], 0), tmp1_v, warping_v);
        st1q_s32(&mut dd.s_ar2_q14[0], 0, tmp2_v);

        let mut ar_v2 = ld1_s32(&ar_shp_q28, 0);
        let mut n_ar_v = vaddq_s32(
            vdupq_n_s32(shaping_order >> 1),
            vqdmulhq_lane_s32::<0>(tmp2_v, ar_v2),
        );

        let mut j = 2i32;
        while j < shaping_order {
            tmp2_v = vsubq_s32(ld1q_s32(&dd.s_ar2_q14[j as usize], 0), tmp1_v);
            tmp2_v = neon_smlawb_lane0(
                ld1q_s32(&dd.s_ar2_q14[(j - 1) as usize], 0),
                tmp2_v,
                warping_v,
            );
            st1q_s32(&mut dd.s_ar2_q14[(j - 1) as usize], 0, tmp1_v);
            n_ar_v = vaddq_s32(n_ar_v, vqdmulhq_lane_s32::<1>(tmp1_v, ar_v2));

            tmp1_v = vsubq_s32(ld1q_s32(&dd.s_ar2_q14[(j + 1) as usize], 0), tmp2_v);
            tmp1_v = neon_smlawb_lane0(ld1q_s32(&dd.s_ar2_q14[j as usize], 0), tmp1_v, warping_v);
            st1q_s32(&mut dd.s_ar2_q14[j as usize], 0, tmp2_v);
            ar_v2 = ld1_s32(&ar_shp_q28, j as usize);
            n_ar_v = vaddq_s32(n_ar_v, vqdmulhq_lane_s32::<0>(tmp2_v, ar_v2));

            j += 2;
        }
        st1q_s32(&mut dd.s_ar2_q14[(shaping_order - 1) as usize], 0, tmp1_v);
        n_ar_v = vaddq_s32(n_ar_v, vqdmulhq_lane_s32::<1>(tmp1_v, ar_v2));
        n_ar_v = vshlq_n_s32::<1>(n_ar_v); // Q11 -> Q12
        n_ar_v = vaddq_s32(
            n_ar_v,
            vqdmulhq_n_s32(
                ld1q_s32(&dd.lf_ar_q14, 0),
                ((tilt_q14 as u32) << 16) as i32 >> 1,
            ),
        );
        n_ar_v = vshlq_n_s32::<2>(n_ar_v); // Q12 -> Q14

        let mut n_lf_v = vqdmulhq_n_s32(
            ld1q_s32(&dd.shape_q14[*smpl_buf_idx as usize], 0),
            lf_shp_q29,
        );
        n_lf_v = vaddq_s32(
            n_lf_v,
            vqdmulhq_n_s32(
                ld1q_s32(&dd.lf_ar_q14, 0),
                ((lf_shp_q14 >> 16) as u32 as i32) << 15,
            ),
        );
        n_lf_v = vshlq_n_s32::<2>(n_lf_v); // Q12 -> Q14

        // Residual: r = x[_i] - (LTP + LPC - n_AR - n_LF)
        let mut r_v = vaddq_s32(n_ar_v, n_lf_v);
        let pred_sum = vaddq_s32(vdupq_n_s32(n_ltp), lpc_v);
        r_v = vsubq_s32(pred_sum, r_v);
        r_v = vrshrq_n_s32::<4>(r_v);
        r_v = vsubq_s32(vdupq_n_s32(x_q10_i), r_v);

        // Flip sign depending on dither
        let sign_v = vreinterpretq_s32_u32(vcltq_s32(seed_v, vdupq_n_s32(0)));
        r_v = veorq_s32(r_v, sign_v);
        r_v = vsubq_s32(r_v, sign_v);
        r_v = vmaxq_s32(r_v, vdupq_n_s32(-(31 << 10)));
        r_v = vminq_s32(r_v, vdupq_n_s32(30 << 10));
        let r_s16 = vmovn_s32(r_v);

        // Quantization
        let (q_best, q_second);
        {
            let mut q1_s16 = vsub_s16(r_s16, vdup_n_s16(offset_q10 as i16));
            let mut q1_q0 = vshr_n_s16::<10>(q1_s16);

            if lambda_q10 > 2048 {
                let rdo_off = (lambda_q10 / 2 - 512) as i16;
                let gt = vcgt_s16(q1_s16, vdup_n_s16(rdo_off));
                let lt = vclt_s16(q1_s16, vdup_n_s16(-rdo_off));
                let mut soff = vbsl_s16(gt, vdup_n_s16(-rdo_off), vdup_n_s16(0));
                soff = vbsl_s16(lt, vdup_n_s16(rdo_off), soff);
                q1_q0 = vreinterpret_s16_u16(vclt_s16(q1_s16, vdup_n_s16(0)));
                q1_q0 = vbsl_s16(vorr_u16(gt, lt), vadd_s16(q1_s16, soff), q1_q0);
                q1_q0 = vshr_n_s16::<10>(q1_q0);
            }

            let eq0 = vceq_s16(q1_q0, vdup_n_s16(0));
            let eq_m1 = vceq_s16(q1_q0, vdup_n_s16(-1));
            let lt_m1 = vclt_s16(q1_q0, vdup_n_s16(-1));

            q1_s16 = vshl_n_s16::<10>(q1_q0);
            let mut ts = vand_s16(
                vreinterpret_s16_u16(vcge_s16(q1_q0, vdup_n_s16(0))),
                vdup_n_s16((offset_q10 - QUANT_LEVEL_ADJUST_Q10) as i16),
            );
            let mut t1s = vadd_s16(q1_s16, ts);
            ts = vbsl_s16(
                lt_m1,
                vdup_n_s16((offset_q10 + QUANT_LEVEL_ADJUST_Q10) as i16),
                vdup_n_s16(0),
            );
            q1_s16 = vadd_s16(q1_s16, ts);
            q1_s16 = vbsl_s16(lt_m1, q1_s16, t1s);
            q1_s16 = vbsl_s16(eq0, vdup_n_s16(offset_q10 as i16), q1_s16);
            q1_s16 = vbsl_s16(
                eq_m1,
                vdup_n_s16((offset_q10 - (1024 - QUANT_LEVEL_ADJUST_Q10)) as i16),
                q1_s16,
            );

            let mut q2_s16 = vadd_s16(q1_s16, vdup_n_s16(1024));
            q2_s16 = vbsl_s16(
                eq0,
                vdup_n_s16((offset_q10 + 1024 - QUANT_LEVEL_ADJUST_Q10) as i16),
                q2_s16,
            );
            q2_s16 = vbsl_s16(eq_m1, vdup_n_s16(offset_q10 as i16), q2_s16);

            // Rate terms
            t1s = q1_s16;
            let mut t2s = q2_s16;
            t1s = vbsl_s16(vorr_u16(eq_m1, lt_m1), vneg_s16(t1s), t1s);
            t2s = vbsl_s16(lt_m1, vneg_s16(t2s), t2s);

            let mut rd1 = vmull_s16(t1s, vdup_n_s16(lambda_q10 as i16));
            let mut rd2 = vmull_s16(t2s, vdup_n_s16(lambda_q10 as i16));

            let rr1 = vsub_s16(r_s16, q1_s16);
            rd1 = vmlal_s16(rd1, rr1, rr1);
            rd1 = vshrq_n_s32::<10>(rd1);

            let rr2 = vsub_s16(r_s16, q2_s16);
            rd2 = vmlal_s16(rd2, rr2, rr2);
            rd2 = vshrq_n_s32::<10>(rd2);

            let rd_v = ld1q_s32(&dd.rd_q10, 0);
            let best_rd = vaddq_s32(rd_v, vminq_s32(rd1, rd2));
            let second_rd = vaddq_s32(rd_v, vmaxq_s32(rd1, rd2));
            st1q_s32(&mut ss[0].rd_q10, 0, best_rd);
            st1q_s32(&mut ss[1].rd_q10, 0, second_rd);

            let cmp = vcltq_s32(rd1, rd2);
            let q1w = vmovl_s16(q1_s16);
            let q2w = vmovl_s16(q2_s16);
            q_best = vbslq_s32(cmp, q1w, q2w);
            q_second = vbslq_s32(cmp, q2w, q1w);
            st1q_s32(&mut ss[0].q_q10, 0, q_best);
            st1q_s32(&mut ss[1].q_q10, 0, q_second);
        }

        // Update states for best (sample 0)
        {
            let exc = vsubq_s32(veorq_s32(vshlq_n_s32::<4>(q_best), sign_v), sign_v);
            let lpc_exc = vaddq_s32(exc, vdupq_n_s32(ltp_pred));
            let xq_v = vaddq_s32(lpc_exc, lpc_v);
            let diff = vsubq_s32(xq_v, vshlq_n_s32::<4>(vdupq_n_s32(x_q10_i)));
            st1q_s32(&mut ss[0].diff_q14, 0, diff);
            let slf = vsubq_s32(diff, n_ar_v);
            st1q_s32(&mut ss[0].s_ltp_shp_q14, 0, vsubq_s32(slf, n_lf_v));
            st1q_s32(&mut ss[0].lf_ar_q14, 0, slf);
            st1q_s32(&mut ss[0].lpc_exc_q14, 0, lpc_exc);
            st1q_s32(&mut ss[0].xq_q14, 0, xq_v);
        }
        // Update states for second-best (sample 1)
        {
            let exc = vsubq_s32(veorq_s32(vshlq_n_s32::<4>(q_second), sign_v), sign_v);
            let lpc_exc = vaddq_s32(exc, vdupq_n_s32(ltp_pred));
            let xq_v = vaddq_s32(lpc_exc, lpc_v);
            let diff = vsubq_s32(xq_v, vshlq_n_s32::<4>(vdupq_n_s32(x_q10_i)));
            st1q_s32(&mut ss[1].diff_q14, 0, diff);
            let slf = vsubq_s32(diff, n_ar_v);
            st1q_s32(&mut ss[1].s_ltp_shp_q14, 0, vsubq_s32(slf, n_lf_v));
            st1q_s32(&mut ss[1].lf_ar_q14, 0, slf);
            st1q_s32(&mut ss[1].lpc_exc_q14, 0, lpc_exc);
            st1q_s32(&mut ss[1].xq_q14, 0, xq_v);
        }

        *smpl_buf_idx = if *smpl_buf_idx != 0 {
            *smpl_buf_idx - 1
        } else {
            DECISION_DELAY - 1
        };
        let mut last_idx = (*smpl_buf_idx + decision_delay + DECISION_DELAY) as usize;
        if last_idx >= DECISION_DELAY as usize {
            last_idx -= DECISION_DELAY as usize;
        }
        if last_idx >= DECISION_DELAY as usize {
            last_idx -= DECISION_DELAY as usize;
        }

        // Find winner
        let mut rd_min = ss[0].rd_q10[0];
        let mut winner = 0usize;
        for k in 1..n_states as usize {
            if ss[0].rd_q10[k] < rd_min {
                rd_min = ss[0].rd_q10[k];
                winner = k;
            }
        }

        // Clear unused states
        if (n_states as usize) < NEON_MAX_DEL_DEC_STATES {
            for k in n_states as usize..NEON_MAX_DEL_DEC_STATES {
                ss[0].rd_q10[k] = 0;
                ss[1].rd_q10[k] = 0;
            }
        }

        // Increase RD of expired states
        let last_rand: [i32; NEON_MAX_DEL_DEC_STATES] =
            array::from_fn(|state| dd.rand_state[last_idx][dd.origins[state][last_idx] as usize]);
        {
            let t = vmvnq_u32(vceqq_s32(
                ld1q_s32(&last_rand, 0),
                vdupq_n_s32(last_rand[winner]),
            ));
            let penalty = vshrq_n_u32::<5>(t);
            let mut s0r = ld1q_s32(&ss[0].rd_q10, 0);
            let mut s1r = ld1q_s32(&ss[1].rd_q10, 0);
            s0r = vaddq_s32(s0r, vreinterpretq_s32_u32(penalty));
            s1r = vaddq_s32(s1r, vreinterpretq_s32_u32(penalty));
            st1q_s32(&mut ss[0].rd_q10, 0, s0r);
            st1q_s32(&mut ss[1].rd_q10, 0, s1r);

            let mut rd_max = ss[0].rd_q10[0];
            let mut rd_min2 = ss[1].rd_q10[0];
            let mut max_ind = 0usize;
            let mut min_ind = 0usize;
            for k in 1..n_states as usize {
                if ss[0].rd_q10[k] > rd_max {
                    rd_max = ss[0].rd_q10[k];
                    max_ind = k;
                }
                if ss[1].rd_q10[k] < rd_min2 {
                    rd_min2 = ss[1].rd_q10[k];
                    min_ind = k;
                }
            }

            if rd_min2 < rd_max {
                // Whole vectors are stored, because the loads after a store to a single lane stall.
                let replaced = vceqq_s32(ld1q_s32(&[0, 1, 2, 3], 0), vdupq_n_s32(max_ind as i32));
                let replace = |v: &mut [i32; NEON_MAX_DEL_DEC_STATES], new: i32| {
                    let merged = vbslq_s32(replaced, vdupq_n_s32(new), ld1q_s32(v, 0));
                    st1q_s32(v, 0, merged);
                };
                for s_lpc_q14 in &mut dd.s_lpc_q14[_i + 1.._i + NSQ_LPC_BUF_LENGTH] {
                    replace(s_lpc_q14, s_lpc_q14[min_ind]);
                }
                for s_ar2_q14 in &mut dd.s_ar2_q14[..shaping_order as usize] {
                    replace(s_ar2_q14, s_ar2_q14[min_ind]);
                }
                let (seed, seed_init) = (dd.seed[min_ind], dd.seed_init[min_ind]);
                replace(&mut dd.seed, seed);
                replace(&mut dd.seed_init, seed_init);
                dd.origins[max_ind] = dd.origins[min_ind];

                let [best, second] = &mut ss;
                replace(&mut best.q_q10, second.q_q10[min_ind]);
                replace(&mut best.rd_q10, second.rd_q10[min_ind]);
                replace(&mut best.xq_q14, second.xq_q14[min_ind]);
                replace(&mut best.lf_ar_q14, second.lf_ar_q14[min_ind]);
                replace(&mut best.diff_q14, second.diff_q14[min_ind]);
                replace(&mut best.s_ltp_shp_q14, second.s_ltp_shp_q14[min_ind]);
                replace(&mut best.lpc_exc_q14, second.lpc_exc_q14[min_ind]);
            }
        }

        // Write delayed samples
        if subfr > 0 || _i as i32 >= decision_delay {
            let lane = dd.origins[winner][last_idx] as usize;
            let oidx = (p_off as isize + _i as isize - decision_delay as isize) as usize;
            pulses[oidx] = (((dd.q_q10[last_idx][lane] >> 9) + 1) >> 1) as i8;
            let xq_val = (i64::from(dd.xq_q14[last_idx][lane])
                * i64::from(delayed_gain_q10[last_idx]))
                >> 16;
            let xidx = (xq_off as isize + _i as isize - decision_delay as isize) as usize;
            nsq.xq[xidx] = neon_rshift_round_sat16(xq_val as i32, 8);
            nsq.s_ltp_shp_q14[(nsq.s_ltp_shp_buf_idx - decision_delay) as usize] =
                dd.shape_q14[last_idx][lane];
            s_ltp_q15[(nsq.s_ltp_buf_idx - decision_delay) as usize] = dd.pred_q15[last_idx][lane];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;

        // Update all states with best candidate
        st1q_s32(&mut dd.lf_ar_q14, 0, ld1q_s32(&ss[0].lf_ar_q14, 0));
        st1q_s32(&mut dd.diff_q14, 0, ld1q_s32(&ss[0].diff_q14, 0));
        st1q_s32(
            &mut dd.s_lpc_q14[NSQ_LPC_BUF_LENGTH + _i],
            0,
            ld1q_s32(&ss[0].xq_q14, 0),
        );
        st1q_s32(
            &mut dd.xq_q14[*smpl_buf_idx as usize],
            0,
            ld1q_s32(&ss[0].xq_q14, 0),
        );
        let q_v = ld1q_s32(&ss[0].q_q10, 0);
        st1q_s32(&mut dd.q_q10[*smpl_buf_idx as usize], 0, q_v);
        st1q_s32(
            &mut dd.pred_q15[*smpl_buf_idx as usize],
            0,
            vshlq_n_s32::<1>(ld1q_s32(&ss[0].lpc_exc_q14, 0)),
        );
        st1q_s32(
            &mut dd.shape_q14[*smpl_buf_idx as usize],
            0,
            ld1q_s32(&ss[0].s_ltp_shp_q14, 0),
        );

        let q_rounded = vrshrq_n_s32::<10>(q_v);
        let seed_upd = vreinterpretq_s32_u32(vaddq_u32(
            vreinterpretq_u32_s32(ld1q_s32(&dd.seed, 0)),
            vreinterpretq_u32_s32(q_rounded),
        ));
        st1q_s32(&mut dd.seed, 0, seed_upd);
        st1q_s32(&mut dd.rand_state[*smpl_buf_idx as usize], 0, seed_upd);
        st1q_s32(&mut dd.rd_q10, 0, ld1q_s32(&ss[0].rd_q10, 0));
        for (lane, origins) in dd.origins.iter_mut().enumerate() {
            origins[*smpl_buf_idx as usize] = lane as u8;
        }
        delayed_gain_q10[*smpl_buf_idx as usize] = gain_q10;
    }

    // Copy LPC state for next subframe
    dd.s_lpc_q14
        .copy_within(length as usize..length as usize + NSQ_LPC_BUF_LENGTH, 0);
}

/// NEON scale_states for del_dec quantizer.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn neon_scale_states(
    cfg: &NsqConfig,
    nsq: &mut silk_nsq_state,
    dd: &mut NeonDelDecStates,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: i32,
    ltp_scale_q14: i32,
    gains_q16: &[i32],
    pitch_l: &[i32],
    signal_type: i32,
    decision_delay: i32,
) {
    let lag = pitch_l[subfr as usize];
    let mut inv_gain_q31 = silk_inverse32_varq(gains_q16[subfr as usize].max(1), 47);

    let inv_gain_q26 = ((inv_gain_q31 >> 4) + 1) >> 1;
    // The loop below reads x16[..subfr_length] and writes x_sc_q10[..subfr_length].
    assert!(x16.len() >= cfg.subfr_length && x_sc_q10.len() >= cfg.subfr_length);
    neon_smulww_loop(
        &x16[..cfg.subfr_length],
        inv_gain_q26,
        &mut x_sc_q10[..cfg.subfr_length],
    );

    if nsq.rewhite_flag != 0 {
        if subfr == 0 {
            inv_gain_q31 = ((silk_smulwb(inv_gain_q31, ltp_scale_q14) as u32) << 2) as i32;
        }
        // The loop below covers s_ltp and s_ltp_q15 from start up to s_ltp_buf_idx.
        assert!(lag + LTP_ORDER as i32 / 2 >= 0);
        assert!(nsq.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2 >= 0);
        assert!(nsq.s_ltp_buf_idx as usize <= s_ltp.len().min(s_ltp_q15.len()));
        let start = (nsq.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2) as usize;
        let end = nsq.s_ltp_buf_idx as usize;
        neon_smulww_loop(&s_ltp[start..end], inv_gain_q31, &mut s_ltp_q15[start..end]);
    }

    if gains_q16[subfr as usize] != nsq.prev_gain_q16 {
        // The loops below cover s_ltp_shp_q14 from s_ltp_shp_buf_idx - ltp_mem_length to
        // s_ltp_shp_buf_idx and, when voiced, s_ltp_q15 up to s_ltp_buf_idx - decision_delay.
        assert!(nsq.s_ltp_shp_buf_idx >= cfg.ltp_mem_length as i32);
        assert!(nsq.s_ltp_shp_buf_idx as usize <= nsq.s_ltp_shp_q14.len());
        if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
            assert!(nsq.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2 >= 0);
            assert!(decision_delay >= 0 && nsq.s_ltp_buf_idx >= decision_delay);
            assert!((nsq.s_ltp_buf_idx - decision_delay) as usize <= s_ltp_q15.len());
        }
        let gain_adj = silk_div32_varq(nsq.prev_gain_q16, gains_q16[subfr as usize], 16);

        if (-65536..65536).contains(&gain_adj) {
            let gv = vdup_n_s32((gain_adj as u32 as i32) << 15);

            let shp_start = (nsq.s_ltp_shp_buf_idx - cfg.ltp_mem_length as i32) as usize;
            let shp_end = nsq.s_ltp_shp_buf_idx as usize;
            let mut shp = nsq.s_ltp_shp_q14[shp_start..shp_end].chunks_exact_mut(8);
            for v8 in shp.by_ref() {
                neon_smulww_small_8(v8, gv);
            }
            for v in shp.into_remainder() {
                *v = silk_smulww(gain_adj, *v);
            }

            if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
                let ps = (nsq.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2) as usize;
                let pe = (nsq.s_ltp_buf_idx - decision_delay) as usize;
                let mut ltp = s_ltp_q15[ps..pe].chunks_exact_mut(8);
                for v8 in ltp.by_ref() {
                    neon_smulww_small_8(v8, gv);
                }
                for v in ltp.into_remainder() {
                    *v = silk_smulww(gain_adj, *v);
                }
            }

            neon_smulww_small_4(&mut dd.lf_ar_q14, gv);
            neon_smulww_small_4(&mut dd.diff_q14, gv);
            for ii in 0..NSQ_LPC_BUF_LENGTH {
                neon_smulww_small_4(&mut dd.s_lpc_q14[ii], gv);
            }
            for ii in 0..MAX_SHAPE_LPC_ORDER as usize {
                neon_smulww_small_4(&mut dd.s_ar2_q14[ii], gv);
            }
            for ii in 0..DECISION_DELAY as usize {
                neon_smulww_small_4(&mut dd.pred_q15[ii], gv);
                neon_smulww_small_4(&mut dd.shape_q14[ii], gv);
            }
        } else {
            let mut gv = vdup_n_s32(((gain_adj & 0x0000FFFF) as u32 as i32) << 15);
            gv = vset_lane_s32::<1>(gain_adj >> 16, gv);

            let shp_start = (nsq.s_ltp_shp_buf_idx - cfg.ltp_mem_length as i32) as usize;
            let shp_end = nsq.s_ltp_shp_buf_idx as usize;
            let mut shp = nsq.s_ltp_shp_q14[shp_start..shp_end].chunks_exact_mut(8);
            for v8 in shp.by_ref() {
                neon_smulww_8(v8, gv);
            }
            for v in shp.into_remainder() {
                *v = silk_smulww(gain_adj, *v);
            }

            if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
                let ps = (nsq.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2) as usize;
                let pe = (nsq.s_ltp_buf_idx - decision_delay) as usize;
                let mut ltp = s_ltp_q15[ps..pe].chunks_exact_mut(8);
                for v8 in ltp.by_ref() {
                    neon_smulww_8(v8, gv);
                }
                for v in ltp.into_remainder() {
                    *v = silk_smulww(gain_adj, *v);
                }
            }

            neon_smulww_4(&mut dd.lf_ar_q14, gv);
            neon_smulww_4(&mut dd.diff_q14, gv);
            for ii in 0..NSQ_LPC_BUF_LENGTH {
                neon_smulww_4(&mut dd.s_lpc_q14[ii], gv);
            }
            for ii in 0..MAX_SHAPE_LPC_ORDER as usize {
                neon_smulww_4(&mut dd.s_ar2_q14[ii], gv);
            }
            for ii in 0..DECISION_DELAY as usize {
                neon_smulww_4(&mut dd.pred_q15[ii], gv);
                neon_smulww_4(&mut dd.shape_q14[ii], gv);
            }
        }

        nsq.prev_gain_q16 = gains_q16[subfr as usize];
    }
}

/// NEON nsq del_dec: complete outer function replacing `silk_nsq_del_dec_c`
/// when 2 < n_states_delayed_decision <= 4 on aarch64.
///
/// Upstream C: silk/arm/NSQ_del_dec_neon_intr.c:silk_NSQ_del_dec_neon
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn silk_nsq_del_dec_neon(
    ps_enc_c: &NsqConfig,
    nsq: &mut silk_nsq_state,
    ps_indices: &mut SideInfoIndices,
    x16: &[i16],
    pulses: &mut [i8],
    pred_coef_q12: &[i16],
    ltpcoef_q14: &[i16],
    ar_q13: &[i16],
    harm_shape_gain_q14: &[i32],
    tilt_q14: &[i32],
    lf_shp_q14: &[i32],
    gains_q16: &[i32],
    pitch_l: &[i32],
    lambda_q10: i32,
    ltp_scale_q14: i32,
) {
    let ltp_mem_len = ps_enc_c.ltp_mem_length;
    let frame_len = ps_enc_c.frame_length;
    let subfr_len = ps_enc_c.subfr_length;
    let n_states = ps_enc_c.n_states_delayed_decision;

    let mut lag = nsq.lag_prev;
    debug_assert!(nsq.prev_gain_q16 != 0);

    let mut dd = NeonDelDecStates::new_zeroed();

    for k in 0..n_states as usize {
        dd.seed[k] = (k as i32 + i32::from(ps_indices.seed)) & 3;
        dd.seed_init[k] = dd.seed[k];
    }
    st1q_s32(&mut dd.lf_ar_q14, 0, vdupq_n_s32(nsq.s_lf_ar_shp_q14));
    st1q_s32(&mut dd.diff_q14, 0, vdupq_n_s32(nsq.s_diff_shp_q14));
    st1q_s32(
        &mut dd.shape_q14[0],
        0,
        vdupq_n_s32(nsq.s_ltp_shp_q14[ltp_mem_len - 1]),
    );
    for ii in 0..NSQ_LPC_BUF_LENGTH {
        st1q_s32(&mut dd.s_lpc_q14[ii], 0, vdupq_n_s32(nsq.s_lpc_q14[ii]));
    }
    for ii in 0..nsq.s_ar2_q14.len() {
        st1q_s32(&mut dd.s_ar2_q14[ii], 0, vdupq_n_s32(nsq.s_ar2_q14[ii]));
    }

    let offset_q10 = i32::from(
        SILK_QUANTIZATION_OFFSETS_Q10[(i32::from(ps_indices.signal_type) >> 1) as usize]
            [ps_indices.quant_offset_type as usize],
    );
    let mut smpl_buf_idx = 0i32;

    let mut ddly = DECISION_DELAY.min(subfr_len as i32);
    if i32::from(ps_indices.signal_type) == TYPE_VOICED {
        let mut pitch_min = pitch_l[0];
        for p in pitch_l.iter().take(ps_enc_c.nb_subfr).skip(1) {
            pitch_min = pitch_min.min(*p);
        }
        ddly = ddly.min(pitch_min - LTP_ORDER as i32 / 2 - 1);
    } else if lag > 0 {
        ddly = ddly.min(lag - LTP_ORDER as i32 / 2 - 1);
    }

    let lsf_interp: i32 = if i32::from(ps_indices.nlsfinterp_coef_q2) == 4 {
        0
    } else {
        1
    };

    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let s_ltp_q15 = &mut s_ltp_q15[..ltp_mem_len + frame_len];
    let mut s_ltp = [0i16; 2 * MAX_FRAME_LENGTH];
    let s_ltp = &mut s_ltp[..ltp_mem_len + frame_len];
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    let x_sc_q10 = &mut x_sc_q10[..subfr_len];
    let mut delayed_gain_q10 = [0i32; DECISION_DELAY as usize];

    let mut pxq_off = ltp_mem_len;
    nsq.s_ltp_shp_buf_idx = ltp_mem_len as i32;
    nsq.s_ltp_buf_idx = ltp_mem_len as i32;
    let mut subfr_ctr = 0i32;
    let mut x16_off = 0usize;
    let mut pulses_off = 0usize;

    for k in 0..ps_enc_c.nb_subfr as i32 {
        let a_off = (((k >> 1) | (1 - lsf_interp)) * MAX_LPC_ORDER as i32) as usize;
        let a_q12 = &pred_coef_q12[a_off..a_off + ps_enc_c.predict_lpcorder as usize];
        let b_off = (k * LTP_ORDER as i32) as usize;
        let b_q14 = &ltpcoef_q14[b_off..b_off + LTP_ORDER];
        let ar_off = (k * MAX_SHAPE_LPC_ORDER) as usize;
        // The NEON quantizer pre-shifts all MAX_SHAPE_LPC_ORDER coefficients of the row and uses
        // the first shaping_lpcorder of them.
        let ar_q13 = &ar_q13[ar_off..ar_off + MAX_SHAPE_LPC_ORDER as usize];

        debug_assert!(harm_shape_gain_q14[k as usize] >= 0);
        let mut hsp = harm_shape_gain_q14[k as usize] >> 2;
        hsp |= (((harm_shape_gain_q14[k as usize] >> 1) as u32) << 16) as i32;

        nsq.rewhite_flag = 0;
        if i32::from(ps_indices.signal_type) == TYPE_VOICED {
            lag = pitch_l[k as usize];
            if k & (3 - ((lsf_interp as u32) << 1) as i32) == 0 {
                if k == 2 {
                    let mut rd_min = dd.rd_q10[0];
                    let mut winner = 0usize;
                    for ii in 1..n_states as usize {
                        if dd.rd_q10[ii] < rd_min {
                            rd_min = dd.rd_q10[ii];
                            winner = ii;
                        }
                    }
                    dd.rd_q10[winner] -= i32::MAX >> 4;
                    let mut rv = ld1q_s32(&dd.rd_q10, 0);
                    rv = vaddq_s32(rv, vdupq_n_s32(i32::MAX >> 4));
                    st1q_s32(&mut dd.rd_q10, 0, rv);

                    neon_copy_winner_state(
                        &dd,
                        ddly,
                        smpl_buf_idx,
                        winner,
                        gains_q16[1],
                        14,
                        pulses,
                        pulses_off,
                        pxq_off,
                        nsq,
                    );
                    subfr_ctr = 0;
                }

                let start_idx =
                    ltp_mem_len as i32 - lag - ps_enc_c.predict_lpcorder - LTP_ORDER as i32 / 2;
                debug_assert!(start_idx > 0);
                silk_lpc_analysis_filter(
                    &mut s_ltp[start_idx as usize..ltp_mem_len],
                    &nsq.xq[(start_idx + k * subfr_len as i32) as usize..]
                        [..ltp_mem_len - start_idx as usize],
                    a_q12,
                );
                nsq.s_ltp_buf_idx = ltp_mem_len as i32;
                nsq.rewhite_flag = 1;
            }
        }

        neon_scale_states(
            ps_enc_c,
            nsq,
            &mut dd,
            &x16[x16_off..x16_off + subfr_len],
            x_sc_q10,
            s_ltp,
            s_ltp_q15,
            k,
            ltp_scale_q14,
            gains_q16,
            pitch_l,
            i32::from(ps_indices.signal_type),
            ddly,
        );

        let fresh_subfr = subfr_ctr;
        subfr_ctr += 1;

        neon_noise_shape_quantizer_del_dec(
            nsq,
            &mut dd,
            i32::from(ps_indices.signal_type),
            x_sc_q10,
            pulses,
            pulses_off,
            pxq_off,
            s_ltp_q15,
            &mut delayed_gain_q10,
            a_q12,
            b_q14,
            ar_q13,
            lag,
            hsp,
            tilt_q14[k as usize],
            lf_shp_q14[k as usize],
            gains_q16[k as usize],
            lambda_q10,
            offset_q10,
            subfr_len as i32,
            fresh_subfr,
            ps_enc_c.shaping_lpcorder,
            ps_enc_c.predict_lpcorder,
            ps_enc_c.warping_q16,
            n_states,
            &mut smpl_buf_idx,
            ddly,
        );

        x16_off += subfr_len;
        pulses_off += subfr_len;
        pxq_off += subfr_len;
    }

    // Find final winner
    let mut rd_min = dd.rd_q10[0];
    let mut winner = 0usize;
    for k in 1..n_states as usize {
        if dd.rd_q10[k] < rd_min {
            rd_min = dd.rd_q10[k];
            winner = k;
        }
    }

    ps_indices.seed = dd.seed_init[winner] as i8;
    let gain_q10 = gains_q16[ps_enc_c.nb_subfr - 1] >> 6;
    neon_copy_winner_state(
        &dd,
        ddly,
        smpl_buf_idx,
        winner,
        gain_q10,
        8,
        pulses,
        pulses_off,
        pxq_off,
        nsq,
    );

    // Copy winner's LPC state
    let mut t_v = vdupq_n_s32(0);
    let mut ii = 0usize;
    while ii + 3 < NSQ_LPC_BUF_LENGTH {
        t_v = vsetq_lane_s32::<0>(dd.s_lpc_q14[ii][winner], t_v);
        t_v = vsetq_lane_s32::<1>(dd.s_lpc_q14[ii + 1][winner], t_v);
        t_v = vsetq_lane_s32::<2>(dd.s_lpc_q14[ii + 2][winner], t_v);
        t_v = vsetq_lane_s32::<3>(dd.s_lpc_q14[ii + 3][winner], t_v);
        st1q_s32(&mut nsq.s_lpc_q14, ii, t_v);
        ii += 4;
    }
    while ii < NSQ_LPC_BUF_LENGTH {
        nsq.s_lpc_q14[ii] = dd.s_lpc_q14[ii][winner];
        ii += 1;
    }

    // Copy winner's AR2 state
    let sar2_len = nsq.s_ar2_q14.len();
    ii = 0;
    while ii + 3 < sar2_len {
        t_v = vsetq_lane_s32::<0>(dd.s_ar2_q14[ii][winner], t_v);
        t_v = vsetq_lane_s32::<1>(dd.s_ar2_q14[ii + 1][winner], t_v);
        t_v = vsetq_lane_s32::<2>(dd.s_ar2_q14[ii + 2][winner], t_v);
        t_v = vsetq_lane_s32::<3>(dd.s_ar2_q14[ii + 3][winner], t_v);
        st1q_s32(&mut nsq.s_ar2_q14, ii, t_v);
        ii += 4;
    }
    while ii < sar2_len {
        nsq.s_ar2_q14[ii] = dd.s_ar2_q14[ii][winner];
        ii += 1;
    }

    nsq.s_lf_ar_shp_q14 = dd.lf_ar_q14[winner];
    nsq.s_diff_shp_q14 = dd.diff_q14[winner];
    nsq.lag_prev = pitch_l[ps_enc_c.nb_subfr - 1];

    nsq.xq.copy_within(frame_len..frame_len + ltp_mem_len, 0);
    nsq.s_ltp_shp_q14
        .copy_within(frame_len..frame_len + ltp_mem_len, 0);
}
