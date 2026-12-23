//! Left/right to mid/side conversion.
//!
//! Upstream C: `silk/stereo_LR_to_MS.c`

use crate::silk::{
    define::{LA_SHAPE_MS, MAX_FRAME_LENGTH, STEREO_INTERP_LEN_MS},
    inlines::silk_div32_varq,
    sigproc_fix::silk_max_int,
    stereo_find_predictor::silk_stereo_find_predictor,
    stereo_quant_pred::silk_stereo_quant_pred,
    structs::stereo_enc_state,
    typedefs::{SILK_INT16_MAX, SILK_INT16_MIN},
};

///
/// `x1` and `x2` are slices starting 2 samples before the frame data
/// (_i.e., they include 2 history samples at index 0..1, frame at 2..frame_length+1).
/// Total length must be `frame_length + 2`.
/// Upstream C: silk/stereo_LR_to_MS.c:silk_stereo_LR_to_MS
#[inline(never)] // Out of line, as in C, so mono encodes do not carry its buffers.
pub(crate) fn silk_stereo_lr_to_ms(
    state: &mut stereo_enc_state,
    x1: &mut [i16],
    x2: &mut [i16],
    frame_idx: usize,
    mid_side_rates_bps: &mut [i32],
    mut total_rate_bps: i32,
    prev_speech_act_q8: i32,
    to_mono: i32,
    fs_k_hz: i32,
    frame_length: i32,
) {
    let mut n: i32;

    let mut sum: i32;
    let mut diff: i32;
    let mut smooth_coef_q16: i32;
    let mut pred_q13: [i32; 2] = [0; 2];
    let mut pred0_q13: i32;
    let mut pred1_q13: i32;
    let mut lp_ratio_q14: i32 = 0;
    let mut hp_ratio_q14: i32 = 0;
    let mut frac_q16: i32;

    let mut width_q14: i32;
    let mut w_q24: i32;

    // x1[0..frame_length+2] — mid is written in-place into x1
    // side is a separate buffer
    let mut side = [0i16; MAX_FRAME_LENGTH + 2];
    let side = &mut side[..frame_length as usize + 2];

    // Compute mid and side from L/R
    // mid[n] = round((x1[n] + x2[n]) / 2), stored in x1[n]
    // side[n] = sat16(round((x1[n] - x2[n]) / 2))
    n = 0;
    while n < frame_length + 2 {
        sum = i32::from(x1[n as usize]) + i32::from(x2[n as usize]);
        diff = i32::from(x1[n as usize]) - i32::from(x2[n as usize]);
        x1[n as usize] = ((sum >> 1) + (sum & 1)) as i16;
        side[n as usize] = ((diff >> 1) + (diff & 1)).clamp(SILK_INT16_MIN, SILK_INT16_MAX) as i16;
        n += 1;
    }

    // Copy state history into the beginning of mid/side (first 2 samples),
    // then save the last 2 samples of mid/side into state for next frame.
    // mid = x1, so we work on x1 directly
    x1[..2].copy_from_slice(&state.s_mid);
    side[..2].copy_from_slice(&state.s_side);
    state
        .s_mid
        .copy_from_slice(&x1[frame_length as usize..frame_length as usize + 2]);
    state
        .s_side
        .copy_from_slice(&side[frame_length as usize..frame_length as usize + 2]);

    // LP/HP decomposition of mid and side
    let mut lp_mid = [0i16; MAX_FRAME_LENGTH];
    let lp_mid = &mut lp_mid[..frame_length as usize];
    let mut hp_mid = [0i16; MAX_FRAME_LENGTH];
    let hp_mid = &mut hp_mid[..frame_length as usize];
    n = 0;
    while n < frame_length {
        // mid = x1
        sum = (((i32::from(x1[n as usize])
            + i32::from(x1[(n + 2) as usize])
            + ((x1[(n + 1) as usize] as u32) << 1) as i32)
            >> (2 - 1))
            + 1)
            >> 1;
        lp_mid[n as usize] = sum as i16;
        hp_mid[n as usize] = (i32::from(x1[(n + 1) as usize]) - sum) as i16;
        n += 1;
    }
    let mut lp_side = [0i16; MAX_FRAME_LENGTH];
    let lp_side = &mut lp_side[..frame_length as usize];
    let mut hp_side = [0i16; MAX_FRAME_LENGTH];
    let hp_side = &mut hp_side[..frame_length as usize];
    n = 0;
    while n < frame_length {
        sum = (((i32::from(side[n as usize])
            + i32::from(side[(n + 2) as usize])
            + ((side[(n + 1) as usize] as u32) << 1) as i32)
            >> (2 - 1))
            + 1)
            >> 1;
        lp_side[n as usize] = sum as i16;
        hp_side[n as usize] = (i32::from(side[(n + 1) as usize]) - sum) as i16;
        n += 1;
    }
    let is10ms_frame: i32 = i32::from(frame_length == 10 * fs_k_hz);
    smooth_coef_q16 = if is10ms_frame != 0 {
        (0.01f64 / 2_f64 * f64::from((1) << 16) + 0.5f64) as i32
    } else {
        (0.01f64 * f64::from((1) << 16) + 0.5f64) as i32
    };
    smooth_coef_q16 =
        ((i64::from(i32::from(prev_speech_act_q8 as i16) * i32::from(prev_speech_act_q8 as i16))
            * i64::from(smooth_coef_q16 as i16))
            >> 16) as i32;
    pred_q13[0_usize] = silk_stereo_find_predictor(
        &mut lp_ratio_q14,
        lp_mid,
        lp_side,
        &mut (&mut state.mid_side_amp_q0)[0..2],
        frame_length,
        smooth_coef_q16,
    );
    pred_q13[1_usize] = silk_stereo_find_predictor(
        &mut hp_ratio_q14,
        hp_mid,
        hp_side,
        &mut (&mut state.mid_side_amp_q0)[2..4],
        frame_length,
        smooth_coef_q16,
    );
    frac_q16 = hp_ratio_q14 + i32::from(lp_ratio_q14 as i16) * 3;
    frac_q16 = if frac_q16 < (f64::from((1) << 16) + 0.5f64) as i32 {
        frac_q16
    } else {
        (f64::from((1) << 16) + 0.5f64) as i32
    };
    total_rate_bps -= if is10ms_frame != 0 { 1200 } else { 600 };
    if total_rate_bps < 1 {
        total_rate_bps = 1;
    }
    let min_mid_rate_bps: i32 = 2000 + i32::from(fs_k_hz as i16) * 600;
    let frac_3_q16: i32 = 3 * frac_q16;
    mid_side_rates_bps[0] = silk_div32_varq(
        total_rate_bps,
        ((i64::from(8 + 5) * ((1) << 16)) as f64 + 0.5f64) as i32 + frac_3_q16,
        16 + 3,
    );
    if mid_side_rates_bps[0] < min_mid_rate_bps {
        mid_side_rates_bps[0] = min_mid_rate_bps;
        mid_side_rates_bps[1] = total_rate_bps - mid_side_rates_bps[0];
        width_q14 = silk_div32_varq(
            ((mid_side_rates_bps[1] as u32) << 1) as i32 - min_mid_rate_bps,
            ((i64::from((f64::from((1) << 16) + 0.5f64) as i32 + frac_3_q16)
                * i64::from(min_mid_rate_bps as i16))
                >> 16) as i32,
            14 + 2,
        );
        width_q14 = if 0 > (f64::from((1) << 14) + 0.5f64) as i32 {
            if width_q14 > 0 {
                0
            } else if width_q14 < (f64::from((1) << 14) + 0.5f64) as i32 {
                (f64::from((1) << 14) + 0.5f64) as i32
            } else {
                width_q14
            }
        } else if width_q14 > (f64::from((1) << 14) + 0.5f64) as i32 {
            (f64::from((1) << 14) + 0.5f64) as i32
        } else if width_q14 < 0 {
            0
        } else {
            width_q14
        };
    } else {
        mid_side_rates_bps[1] = total_rate_bps - mid_side_rates_bps[0];
        width_q14 = (f64::from((1) << 14) + 0.5f64) as i32;
    }
    state.smth_width_q14 = (i64::from(state.smth_width_q14)
        + ((i64::from(width_q14 - i32::from(state.smth_width_q14))
            * i64::from(smooth_coef_q16 as i16))
            >> 16)) as i32 as i16;
    state.mid_only_flags[frame_idx] = 0;
    if to_mono != 0 {
        width_q14 = 0;
        pred_q13[0_usize] = 0;
        pred_q13[1_usize] = 0;
        silk_stereo_quant_pred(&mut pred_q13, &mut state.pred_ix[frame_idx]);
    } else if i32::from(state.width_prev_q14) == 0
        && (8 * total_rate_bps < 13 * min_mid_rate_bps
            || (((i64::from(frac_q16) * i64::from(state.smth_width_q14)) >> 16) as i32)
                < (0.05f64 * f64::from((1) << 14) + 0.5f64) as i32)
    {
        pred_q13[0_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
        pred_q13[1_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
        silk_stereo_quant_pred(&mut pred_q13, &mut state.pred_ix[frame_idx]);
        width_q14 = 0;
        pred_q13[0_usize] = 0;
        pred_q13[1_usize] = 0;
        mid_side_rates_bps[0] = total_rate_bps;
        mid_side_rates_bps[1] = 0;
        state.mid_only_flags[frame_idx] = 1;
    } else if i32::from(state.width_prev_q14) != 0
        && (8 * total_rate_bps < 11 * min_mid_rate_bps
            || (((i64::from(frac_q16) * i64::from(state.smth_width_q14)) >> 16) as i32)
                < (0.02f64 * f64::from((1) << 14) + 0.5f64) as i32)
    {
        pred_q13[0_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
        pred_q13[1_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
        silk_stereo_quant_pred(&mut pred_q13, &mut state.pred_ix[frame_idx]);
        width_q14 = 0;
        pred_q13[0_usize] = 0;
        pred_q13[1_usize] = 0;
    } else if i32::from(state.smth_width_q14) > (0.95f64 * f64::from((1) << 14) + 0.5f64) as i32 {
        silk_stereo_quant_pred(&mut pred_q13, &mut state.pred_ix[frame_idx]);
        width_q14 = (f64::from((1) << 14) + 0.5f64) as i32;
    } else {
        pred_q13[0_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
        pred_q13[1_usize] =
            (i32::from(state.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
        silk_stereo_quant_pred(&mut pred_q13, &mut state.pred_ix[frame_idx]);
        width_q14 = i32::from(state.smth_width_q14);
    }
    if i32::from(state.mid_only_flags[frame_idx]) == 1 {
        state.silent_side_len = (i32::from(state.silent_side_len)
            + (frame_length - STEREO_INTERP_LEN_MS as i32 * fs_k_hz))
            as i16;
        if i32::from(state.silent_side_len) < LA_SHAPE_MS * fs_k_hz {
            state.mid_only_flags[frame_idx] = 0;
        } else {
            state.silent_side_len = 10000;
        }
    } else {
        state.silent_side_len = 0;
    }
    if i32::from(state.mid_only_flags[frame_idx]) == 0 && mid_side_rates_bps[1] < 1 {
        mid_side_rates_bps[1] = 1;
        mid_side_rates_bps[0] = silk_max_int(1, total_rate_bps - mid_side_rates_bps[1]);
    }
    pred0_q13 = -i32::from(state.pred_prev_q13[0_usize]);
    pred1_q13 = -i32::from(state.pred_prev_q13[1_usize]);
    w_q24 = ((state.width_prev_q14 as u32) << 10) as i32;
    let denom_q16: i32 = ((1) << 16) / (8 * fs_k_hz);
    let delta0_q13: i32 =
        -((((i32::from((pred_q13[0_usize] - i32::from(state.pred_prev_q13[0_usize])) as i16)
            * i32::from(denom_q16 as i16))
            >> (16 - 1))
            + 1)
            >> 1);
    let delta1_q13: i32 =
        -((((i32::from((pred_q13[1_usize] - i32::from(state.pred_prev_q13[1_usize])) as i16)
            * i32::from(denom_q16 as i16))
            >> (16 - 1))
            + 1)
            >> 1);
    let deltaw_q24: i32 = ((((i64::from(width_q14 - i32::from(state.width_prev_q14))
        * i64::from(denom_q16 as i16))
        >> 16) as i32 as u32)
        << 10) as i32;

    // Interpolation loop: reconstruct x2 (side channel) from mid and side
    // mid = x1 (in-place), x2 is overwritten with the reconstructed side signal
    n = 0;
    while n < STEREO_INTERP_LEN_MS as i32 * fs_k_hz {
        pred0_q13 += delta0_q13;
        pred1_q13 += delta1_q13;
        w_q24 += deltaw_q24;
        sum = (((i32::from(x1[n as usize])
            + i32::from(x1[(n + 2) as usize])
            + ((x1[(n + 1) as usize] as u32) << 1) as i32) as u32)
            << 9) as i32;
        sum = (i64::from(((i64::from(w_q24) * i64::from(side[(n + 1) as usize])) >> 16) as i32)
            + ((i64::from(sum) * i64::from(pred0_q13 as i16)) >> 16)) as i32;
        sum = (i64::from(sum)
            + ((i64::from(((i32::from(x1[(n + 1) as usize]) as u32) << 11) as i32)
                * i64::from(pred1_q13 as i16))
                >> 16)) as i32;
        // x2 output is at offset n-1 relative to mid; but since our slices start 2 before frame,
        // x2[n-1] in the original code with mid=x1-2 corresponds to x2[n-1] here
        // Original: *x2.offset((n-1) as isize) where x2 starts at frame data
        // But our x2 slice also starts 2 before frame data, same as x1.
        // In the c code, x2 was pointing at frame start (offset 2 in input_buf).
        // mid was x1-2 = pointing 2 before frame start.
        // The output was *x2.offset((n-1) as isize) = x2[n-1] relative to frame start.
        // But in our caller, x2 also starts 2 before frame start (same offset as x1).
        // So we need x2[n-1+2] = x2[n+1] to match.
        // Wait, let me re-examine...
        // In the c caller (enc_API.rs): x1 = &input_buf[2], x2 = &input_buf[2]
        // In c original: mid = x1 - 2 = &input_buf[0]
        // Output: x2[n-1] where n goes from 0..interp_len
        // But our x1 starts at input_buf[0] (caller passes &input_buf[0..frame_length+2])
        // so mid = x1 directly (no offset needed)
        // x2 also starts at input_buf[0], so output x2[n-1]... but n starts at 0, giving x2[-1]?
        //
        // Actually in the original, the caller passes &input_buf[2] for both x1 and x2.
        // mid = x1 - 2 = &input_buf[0], and mid[n] for n=0..frame_length+2 covers input_buf[0..frame_length+2]
        // x2[n-1] for n=0 gives x2[-1] = input_buf[1], which is the last history sample.
        //
        // For our safe version, we'll change the caller to pass &input_buf[0..frame_length+2]
        // for both x1 and x2, and adjust the x2 write index accordingly.
        // x2 output index: in c, x2.offset(n-1) = input_buf[2 + n - 1] = input_buf[n+1]
        // In our version with x2 starting at input_buf[0]: x2[n+1]
        x2[(n + 1) as usize] =
            (((sum >> (8 - 1)) + 1) >> 1).clamp(SILK_INT16_MIN, SILK_INT16_MAX) as i16;
        n += 1;
    }
    pred0_q13 = -pred_q13[0_usize];
    pred1_q13 = -pred_q13[1_usize];
    w_q24 = ((width_q14 as u32) << 10) as i32;
    n = STEREO_INTERP_LEN_MS as i32 * fs_k_hz;
    while n < frame_length {
        sum = (((i32::from(x1[n as usize])
            + i32::from(x1[(n + 2) as usize])
            + ((x1[(n + 1) as usize] as u32) << 1) as i32) as u32)
            << 9) as i32;
        sum = (i64::from(((i64::from(w_q24) * i64::from(side[(n + 1) as usize])) >> 16) as i32)
            + ((i64::from(sum) * i64::from(pred0_q13 as i16)) >> 16)) as i32;
        sum = (i64::from(sum)
            + ((i64::from(((i32::from(x1[(n + 1) as usize]) as u32) << 11) as i32)
                * i64::from(pred1_q13 as i16))
                >> 16)) as i32;
        x2[(n + 1) as usize] =
            (((sum >> (8 - 1)) + 1) >> 1).clamp(SILK_INT16_MIN, SILK_INT16_MAX) as i16;
        n += 1;
    }
    state.pred_prev_q13[0_usize] = pred_q13[0_usize] as i16;
    state.pred_prev_q13[1_usize] = pred_q13[1_usize] as i16;
    state.width_prev_q14 = width_q14 as i16;
}
