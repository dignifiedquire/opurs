//! Linear prediction filters in fixed point.
//!
//! Upstream C: `silk/LPC_inv_pred_gain.c`
//! Upstream C: `silk/LPC_analysis_filter.c`
//! Upstream C: `silk/LPC_fit.c`
//! Upstream C: `silk/bwexpander.c`
//! Upstream C: `silk/bwexpander_32.c`

use std::cmp;

use crate::silk::{
    constants::MAX_PREDICTION_POWER_GAIN,
    fixed_point::{
        SILK_FIX_CONST, SILK_MAX_ORDER_LPC, silk_clz32, silk_inverse32_varq, silk_rshift_round,
        silk_rshift_round64, silk_sat16, silk_smmul, silk_smulww,
    },
};

const QA: i32 = 24;
const A_LIMIT: i32 = SILK_FIX_CONST!(0.99975, QA);

/// Upstream C: silk/LPC_inv_pred_gain.c:MUL32_FRAC_Q
fn mul32_frac_q(a32: i32, b32: i32, q: i32) -> i32 {
    silk_rshift_round64(i64::from(a32) * i64::from(b32), q) as i32
}

///
/// Compute inverse of LPC prediction gain, and test if LPC coefficients are stable (all poles within unit circle)
///
/// ```text
///                              O   Returns inverse prediction gain in energy domain, Q30
/// a_qa[ SILK_MAX_ORDER_LPC ]   I   Prediction coefficients
/// order                        I   Prediction order
/// ```
/// Upstream C: silk/LPC_inv_pred_gain.c:LPC_inverse_pred_gain_QA_c
fn lpc_inverse_pred_gain_qa_c(a_qa: &mut [i32]) -> i32 {
    let order = a_qa.len();

    let mut inv_gain_q30 = SILK_FIX_CONST!(1.0, 30);
    let mut k = order - 1;
    while k > 0 {
        /* Check for stability */
        if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
            return 0;
        }

        /* Set RC equal to negated AR coef */
        let rc_q31 = -(a_qa[k] << (31 - QA));

        /* rc_mult1_q30 range: [ 1 : 2^30 ] */
        let rc_mult1_q30 = SILK_FIX_CONST!(1.0, 30) - silk_smmul(rc_q31, rc_q31);

        /* Update inverse gain */
        /* inv_gain_q30 range: [ 0 : 2^30 ] */
        inv_gain_q30 = silk_smmul(inv_gain_q30, rc_mult1_q30) << 2;
        if inv_gain_q30 < SILK_FIX_CONST!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
            return 0;
        }

        /* rc_mult2 range: [ 2^30 : i32::MAX ] */
        let mult2_q = 32 - silk_clz32(rc_mult1_q30.abs());
        let rc_mult2 = silk_inverse32_varq(rc_mult1_q30, mult2_q + 30);

        /* Update AR coefficient */
        let mut n = 0;
        while n < k.div_ceil(2) {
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

    /* Check for stability */
    if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
        return 0;
    }

    /* Set RC equal to negated AR coef */
    let rc_q31 = -(a_qa[0] << (31 - QA));

    /* Range: [ 1 : 2^30 ] */
    let rc_mult1_q30 = SILK_FIX_CONST!(1.0, 30) - silk_smmul(rc_q31, rc_q31);

    /* Update inverse gain */
    /* Range: [ 0 : 2^30 ] */
    let inv_gain_q30 = silk_smmul(inv_gain_q30, rc_mult1_q30) << 2;
    if inv_gain_q30 < SILK_FIX_CONST!(f64::from(1.0 / MAX_PREDICTION_POWER_GAIN), 30) {
        0
    } else {
        inv_gain_q30
    }
}

///
/// Compute inverse of LPC prediction gain, and test if LPC coefficients are stable (all poles within unit circle).
///
/// ```text
///         O   Returns inverse prediction gain in energy domain, Q30
/// a_q12   I   Prediction coefficients, Q12 [order]
/// order   I   Prediction order
/// ```
/// Upstream C: silk/LPC_inv_pred_gain.c:silk_LPC_inverse_pred_gain_c
#[inline]
#[must_use]
pub fn silk_lpc_inverse_pred_gain_c(a_q12: &[i16]) -> i32 {
    let mut atmp_qa: [i32; SILK_MAX_ORDER_LPC] = [0; 24];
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
    lpc_inverse_pred_gain_qa_c(atmp_qa)
}

///
/// LPC analysis filter
///
/// NB! State is kept internally and the
/// filter always starts with zero state
/// first d output samples are set to zero
///
/// ```text
/// out   O   Output signal
/// in    I   Input signal
/// b     I   MA prediction coefficients, Q12 [Order]
/// len   I   Signal length
/// d     I   Filter Order
/// ```
/// Upstream C: silk/LPC_analysis_filter.c:silk_LPC_analysis_filter
#[inline]
pub fn silk_lpc_analysis_filter(out: &mut [i16], input: &[i16], b: &[i16]) {
    let len = input.len();
    let d = b.len();

    assert!(d >= 6);
    assert_eq!(d % 2, 0);
    assert!(d <= len);
    assert_eq!(out.len(), len);

    /* The oldest input sample of each window comes first, and so must its coefficient */
    let mut b_oldest_first = [0i16; SILK_MAX_ORDER_LPC];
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
        let out32 = silk_rshift_round(out32_q12, 12);

        /* Saturate output */
        *out = silk_sat16(out32) as i16;
    }

    /* Set first d output samples to zero */
    out[..d].fill(0);
}

///
/// Convert int32 coefficients to int16 coefs and make sure there's no wrap-around
///
/// ```text
/// a_qout   O     Output signal
/// a_qin    I/O   Input signal
/// qout     I     Input Q domain
/// qin      I     Input Q domain
/// d        I     Filter Order
/// ```
/// Upstream C: silk/LPC_fit.c:silk_LPC_fit
#[inline]
pub(crate) fn silk_lpc_fit(a_qout: &mut [i16], a_qin: &mut [i32], qout: i32, qin: i32) {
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
        maxabs = silk_rshift_round(maxabs, qin - qout);

        if maxabs > i32::from(i16::MAX) {
            /* Reduce magnitude of prediction coefficients */
            maxabs = cmp::min(maxabs, 163838); /* ( i32::MAX >> 14 ) + i16::MAX = 163838 */
            let chirp_q16 = SILK_FIX_CONST!(0.999f64, 16)
                - ((maxabs - i32::from(i16::MAX)) << 14) / ((maxabs * (idx as i32 + 1)) >> 2);
            silk_bwexpander_32(a_qin, chirp_q16);
        } else {
            break;
        }

        _i += 1;
    }

    if _i == 10 {
        /* Reached the last iteration, clip the coefficients */
        for (out, input) in a_qout.iter_mut().zip(a_qin.iter_mut()) {
            *out = silk_sat16(silk_rshift_round(*input, qin - qout)) as i16;
            *input = i32::from(*out) << (qin - qout);
        }
    } else {
        for (out, input) in a_qout.iter_mut().zip(a_qin.iter()) {
            *out = silk_rshift_round(*input, qin - qout) as i16;
        }
    };
}

///
/// Chirp (bandwidth expand) LP AR filter
///
/// `ar`:        I/O  AR filter to be expanded (without leading 1)
/// `d`:         I    number of parameters in the AR filter
/// `chirp_q16`: I    chirp factor (typically in the range 0 to 1)
/// Upstream C: silk/bwexpander.c:silk_bwexpander
pub(crate) fn silk_bwexpander(ar: &mut [i16], mut chirp_q16: i32) {
    let d = ar.len();

    let chirp_minus_one_q16: i32 = chirp_q16 - 65536;

    /* NB: Dont use silk_smulwb, instead of silk_rshift_round( silk_MUL(), 16 ), below.  */
    /* Bias in silk_smulwb can lead to unstable filters                                */
    for a in ar[..d - 1].iter_mut() {
        *a = silk_rshift_round(chirp_q16 * i32::from(*a), 16) as i16;
        chirp_q16 += silk_rshift_round(chirp_q16 * chirp_minus_one_q16, 16);
    }

    ar[d - 1] = silk_rshift_round(chirp_q16 * i32::from(ar[d - 1]), 16) as i16;
}

///
/// Chirp (bandwidth expand) LP AR filter
///
/// ```text
/// ar          I/O   AR filter to be expanded (without leading 1)
/// d           I     Length of ar
/// chirp_q16   I     Chirp factor in Q16
/// ```
/// Upstream C: silk/bwexpander_32.c:silk_bwexpander_32
pub(crate) fn silk_bwexpander_32(ar: &mut [i32], mut chirp_q16: i32) {
    let d = ar.len();

    let chirp_minus_one_q16: i32 = chirp_q16 - 65536;

    for ar in ar.iter_mut().take(d - 1) {
        *ar = silk_smulww(chirp_q16, *ar);
        chirp_q16 += silk_rshift_round(chirp_q16 * chirp_minus_one_q16, 16);
    }

    ar[d - 1] = silk_smulww(chirp_q16, ar[d - 1]);
}
