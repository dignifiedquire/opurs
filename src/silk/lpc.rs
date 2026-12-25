//! Linear prediction filters in fixed point.
//!
//! Upstream C: `silk/LPC_inv_pred_gain.c`
//! Upstream C: `silk/LPC_analysis_filter.c`
//! Upstream C: `silk/LPC_fit.c`
//! Upstream C: `silk/bwexpander.c`
//! Upstream C: `silk/bwexpander_32.c`

use core::cmp;

use crate::silk::{
    constants::MAX_PREDICTION_POWER_GAIN,
    fixed_point::{
        MAX_FILTER_ORDER, clz32, fix_const, inverse32_varq, rshift_round, rshift_round64, sat16,
        smmul, smulww,
    },
};

const QA: i32 = 24;
const A_LIMIT: i32 = fix_const!(0.99975, QA);

/// Upstream C: silk/LPC_inv_pred_gain.c:MUL32_FRAC_Q
fn mul32_frac_q(a32: i32, b32: i32, q: i32) -> i32 {
    rshift_round64(i64::from(a32) * i64::from(b32), q) as i32
}

/// Returns the result of [`lpc_inverse_pred_gain_scalar`], and overwrites `a_qa`.
///
/// Upstream C: silk/LPC_inv_pred_gain.c:LPC_inverse_pred_gain_QA_c
fn lpc_inverse_pred_gain_qa_scalar(a_qa: &mut [i32]) -> i32 {
    let order = a_qa.len();

    let mut inv_gain_q30 = fix_const!(1.0, 30);
    let mut k = order - 1;
    while k > 0 {
        /* Check for stability */
        if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
            return 0;
        }

        /* Set RC equal to negated AR coef */
        let rc_q31 = -(a_qa[k] << (31 - QA));

        /* rc_mult1_q30 range: [ 1 : 2^30 ] */
        let rc_mult1_q30 = fix_const!(1.0, 30) - smmul(rc_q31, rc_q31);

        /* Update inverse gain */
        /* inv_gain_q30 range: [ 0 : 2^30 ] */
        inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
        if inv_gain_q30 < fix_const!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
            return 0;
        }

        /* rc_mult2 range: [ 2^30 : i32::MAX ] */
        let mult2_q = 32 - clz32(rc_mult1_q30.abs());
        let rc_mult2 = inverse32_varq(rc_mult1_q30, mult2_q + 30);

        /* Update AR coefficient */
        let mut n = 0;
        while n < k.div_ceil(2) {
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

    /* Check for stability */
    if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
        return 0;
    }

    /* Set RC equal to negated AR coef */
    let rc_q31 = -(a_qa[0] << (31 - QA));

    /* Range: [ 1 : 2^30 ] */
    let rc_mult1_q30 = fix_const!(1.0, 30) - smmul(rc_q31, rc_q31);

    /* Update inverse gain */
    /* Range: [ 0 : 2^30 ] */
    let inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
    if inv_gain_q30 < fix_const!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
        0
    } else {
        inv_gain_q30
    }
}

/// Returns the inverse of the prediction gain in Q30, in the energy domain.
///
/// The result is 0 if the filter is unstable, or if its gain is above
/// `MAX_PREDICTION_POWER_GAIN`.
///
/// Upstream C: silk/LPC_inv_pred_gain.c:silk_LPC_inverse_pred_gain_c
#[inline]
#[must_use]
pub fn lpc_inverse_pred_gain_scalar(a_q12: &[i16]) -> i32 {
    let mut atmp_qa: [i32; MAX_FILTER_ORDER] = [0; 24];
    let mut dc_resp: i32 = 0;

    let atmp_qa = &mut atmp_qa[..a_q12.len()];

    /* Increase q domain of the AR coefficients */
    let mut k = 0;
    while k < a_q12.len() {
        dc_resp += i32::from(a_q12[k]);
        atmp_qa[k] = i32::from(a_q12[k]) << (QA - 12);
        k += 1;
    }
    /* If the DC is unstable, we don't even need to do the full calculations */
    if dc_resp >= 4096 {
        return 0;
    }
    lpc_inverse_pred_gain_qa_scalar(atmp_qa)
}

/// Writes the prediction error of the LPC coefficients `b` in Q12 to `out`.
///
/// The first `b.len()` samples of `out` are 0, because `input` has no samples
/// to predict them from.
///
/// Upstream C: silk/LPC_analysis_filter.c:silk_LPC_analysis_filter
#[inline]
pub fn lpc_analysis_filter(out: &mut [i16], input: &[i16], b: &[i16]) {
    let len = input.len();
    let d = b.len();

    assert!(d >= 6);
    assert_eq!(d % 2, 0);
    assert!(d <= len);
    assert_eq!(out.len(), len);

    /* The oldest input sample of each window comes first, and so must its coefficient */
    let mut b_oldest_first = [0i16; MAX_FILTER_ORDER];
    let b_oldest_first = &mut b_oldest_first[..d];
    for (reversed, &b) in b_oldest_first.iter_mut().zip(b.iter().rev()) {
        *reversed = b;
    }

    for (out, window) in out[d..].iter_mut().zip(input.windows(d + 1)) {
        /* Allowing wrap around so that two wraps can cancel each other. The rare
        cases where the result wraps around can only be triggered by invalid streams*/
        let mut out32_q12 = 0i32;
        for (&input, &b) in window.iter().zip(&*b_oldest_first) {
            out32_q12 = out32_q12.wrapping_add(i32::from(input) * i32::from(b));
        }
        /* Subtract prediction */
        out32_q12 = (i32::from(window[d]) << 12).wrapping_sub(out32_q12);

        /* Scale to Q0 */
        let out32 = rshift_round(out32_q12, 12);

        /* Saturate output */
        *out = sat16(out32) as i16;
    }

    /* Set first d output samples to zero */
    out[..d].fill(0);
}

/// Converts LPC coefficients from Q`qin` to Q`qout`, and makes them fit in an `i16`.
///
/// If a coefficient is too large, the bandwidth of `a_qin` is expanded. What is
/// still too large after 10 rounds is clipped.
///
/// Upstream C: silk/LPC_fit.c:silk_LPC_fit
#[inline]
pub(crate) fn lpc_fit(a_qout: &mut [i16], a_qin: &mut [i32], qout: i32, qin: i32) {
    let d = a_qout.len();
    assert_eq!(a_qin.len(), d);

    /* Limit the maximum absolute value of the prediction coefficients, so that they'll fit in int16 */
    let mut _i = 0;
    while _i < 10 {
        /* Find maximum absolute value and its index */
        let mut maxabs = 0;
        let mut idx = 0;
        let mut k = 0;
        while k < d {
            let absval = a_qin[k].abs();
            if absval > maxabs {
                maxabs = absval;
                idx = k;
            }
            k += 1;
        }
        maxabs = rshift_round(maxabs, qin - qout);

        if maxabs > i32::from(i16::MAX) {
            /* Reduce magnitude of prediction coefficients */
            maxabs = cmp::min(maxabs, 163838); /* ( i32::MAX >> 14 ) + i16::MAX = 163838 */
            let chirp_q16 = fix_const!(0.999f64, 16)
                - ((maxabs - i32::from(i16::MAX)) << 14) / ((maxabs * (idx as i32 + 1)) >> 2);
            bwexpander_32(a_qin, chirp_q16);
        } else {
            break;
        }

        _i += 1;
    }

    if _i == 10 {
        /* Reached the last iteration, clip the coefficients */
        for (out, input) in a_qout.iter_mut().zip(a_qin.iter_mut()) {
            *out = sat16(rshift_round(*input, qin - qout)) as i16;
            *input = i32::from(*out) << (qin - qout);
        }
    } else {
        for (out, input) in a_qout.iter_mut().zip(a_qin.iter()) {
            *out = rshift_round(*input, qin - qout) as i16;
        }
    };
}

/// Expands the bandwidth of an LPC filter by scaling `ar[i]` with `chirp^(i + 1)`.
///
/// `ar` has no leading 1. The chirp factor is usually between 0 and 1.
///
/// Upstream C: silk/bwexpander.c:silk_bwexpander
pub(crate) fn bwexpander(ar: &mut [i16], mut chirp_q16: i32) {
    let d = ar.len();

    let chirp_minus_one_q16: i32 = chirp_q16 - 65536;

    /* NB: Dont use smulwb, instead of rshift_round( silk_MUL(), 16 ), below.  */
    /* Bias in smulwb can lead to unstable filters                                */
    for a in ar[..d - 1].iter_mut() {
        *a = rshift_round(chirp_q16 * i32::from(*a), 16) as i16;
        chirp_q16 += rshift_round(chirp_q16 * chirp_minus_one_q16, 16);
    }

    ar[d - 1] = rshift_round(chirp_q16 * i32::from(ar[d - 1]), 16) as i16;
}

/// Expands the bandwidth of a 32-bit LPC filter as in [`bwexpander`].
///
/// Upstream C: silk/bwexpander_32.c:silk_bwexpander_32
pub(crate) fn bwexpander_32(ar: &mut [i32], mut chirp_q16: i32) {
    let d = ar.len();

    let chirp_minus_one_q16: i32 = chirp_q16 - 65536;

    for ar in ar.iter_mut().take(d - 1) {
        *ar = smulww(chirp_q16, *ar);
        chirp_q16 += rshift_round(chirp_q16 * chirp_minus_one_q16, 16);
    }

    ar[d - 1] = smulww(chirp_q16, ar[d - 1]);
}
