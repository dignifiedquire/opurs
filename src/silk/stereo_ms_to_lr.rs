//! Mid/side to left/right conversion.
//!
//! Upstream c: `silk/stereo_MS_to_LR.c`

use std::iter;

use crate::silk::{
    define::STEREO_INTERP_LEN_MS,
    macros::{silk_smlawb, silk_smulbb},
    sigproc_fix::{silk_rshift_round, silk_sat16},
    structs::stereo_dec_state,
};

/// Convert adaptive Mid/Side representation to Left/Right stereo signal
///
/// ```text
/// state          I/O   State
/// x1[]           I/O   Left input signal, becomes mid signal
/// x2[]           I/O   Right input signal, becomes side signal
/// pred_q13[]     I     Predictors
/// fs_k_hz         I     Samples rate (kHz)
/// frame_length   I     Number of samples
/// ```
/// Upstream c: silk/stereo_MS_to_LR.c:silk_stereo_MS_to_LR
pub(crate) fn silk_stereo_ms_to_lr(
    state: &mut stereo_dec_state,
    x1: &mut [i16],
    x2: &mut [i16],
    pred_q13: &[i32; 2],
    fs_k_hz: usize,
    frame_length: i32,
) {
    let frame_length = frame_length as usize;

    assert_eq!(x1.len(), x2.len());
    assert_eq!(x1.len(), frame_length + 2);
    assert!(STEREO_INTERP_LEN_MS * fs_k_hz <= frame_length);

    /* Buffering */
    x1[..2].copy_from_slice(&state.s_mid);
    x2[..2].copy_from_slice(&state.s_side);

    state.s_mid[..2].copy_from_slice(&x1[frame_length..]);
    state.s_side[..2].copy_from_slice(&x2[frame_length..]);

    /* Interpolate predictors and add prediction to side channel */
    let mut pred0_q13 = i32::from(state.pred_prev_q13[0]);
    let mut pred1_q13 = i32::from(state.pred_prev_q13[1]);
    let denom_q16 = ((1) << 16) / (8 * fs_k_hz) as i32;
    let delta0_q13 = silk_rshift_round(
        silk_smulbb(pred_q13[0] - i32::from(state.pred_prev_q13[0]), denom_q16),
        16,
    );
    let delta1_q13 = silk_rshift_round(
        silk_smulbb(pred_q13[1] - i32::from(state.pred_prev_q13[1]), denom_q16),
        16,
    );

    let predict_side = |side: &mut i16, mid: &[i16], pred0_q13: i32, pred1_q13: i32| {
        let sum = (i32::from(mid[0]) + i32::from(mid[2]) + (i32::from(mid[1]) << 1)) << 9; /* Q11 */
        let sum = silk_smlawb(i32::from(*side) << 8, sum, pred0_q13); /* Q8  */
        let sum = silk_smlawb(sum, i32::from(mid[1]) << 11, pred1_q13); /* Q8  */
        *side = silk_sat16(silk_rshift_round(sum, 8)) as i16;
    };
    let interp_length = STEREO_INTERP_LEN_MS * fs_k_hz;
    let (interp_side, side) = x2[1..=frame_length].split_at_mut(interp_length);
    for (side, mid) in interp_side.iter_mut().zip(x1.windows(3)) {
        pred0_q13 += delta0_q13;
        pred1_q13 += delta1_q13;
        predict_side(side, mid, pred0_q13, pred1_q13);
    }
    for (side, mid) in side.iter_mut().zip(x1[interp_length..].windows(3)) {
        predict_side(side, mid, pred_q13[0], pred_q13[1]);
    }
    state.pred_prev_q13[0] = pred_q13[0] as i16;
    state.pred_prev_q13[1] = pred_q13[1] as i16;

    /* Convert to left/right signals */
    for (x1, x2) in iter::zip(&mut x1[1..=frame_length], &mut x2[1..=frame_length]) {
        let (mid, side) = (*x1, *x2);
        *x1 = mid.saturating_add(side);
        *x2 = mid.saturating_sub(side);
    }
}
