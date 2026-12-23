//! Core SILK decoder.
//!
//! Upstream C: `silk/decode_core.c`

use crate::silk::{
    define::{
        LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH,
        QUANT_LEVEL_ADJUST_Q10, TYPE_VOICED,
    },
    inlines::{silk_div32_varq, silk_inverse32_varq},
    lpc_analysis_filter::silk_lpc_analysis_filter,
    macros::{silk_smlawb, silk_smulwb, silk_smulww},
    sigproc_fix::{SILK_FIX_CONST, silk_lshift_sat32, silk_rand, silk_rshift_round, silk_sat16},
    structs::{silk_decoder_control, silk_decoder_state},
    tables_other::SILK_QUANTIZATION_OFFSETS_Q10,
};

/// Filters the residual of a subframe with the LPC synthesis filter, and scales it to speech.
///
/// `s_lpc_q14` starts with the last `MAX_LPC_ORDER` samples and receives the new ones after them.
#[inline]
fn synthesize_speech<const ORDER: usize>(
    s_lpc_q14: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32],
    a_q12: &[i16],
    gain_q10: i32,
    xq: &mut [i16],
) {
    let mut a_q12_oldest_first = [0i16; ORDER];
    a_q12_oldest_first.copy_from_slice(a_q12);
    a_q12_oldest_first.reverse();
    let (a_q12_older, a_q12_newest) = a_q12_oldest_first.split_at(ORDER - 1);

    let s_lpc_q14 = &mut s_lpc_q14[MAX_LPC_ORDER - ORDER..];
    let mut newest_q14 = s_lpc_q14[ORDER - 1];
    for (i, (&res_q14, xq)) in res_q14.iter().zip(xq).enumerate() {
        let window = &mut s_lpc_q14[i..][..ORDER + 1];
        // Avoids introducing a bias because the products always round to -inf.
        // The newest sample has just been computed, so its product must come last. A single sum of
        // either width lets the compiler add it first, and every sample waits for the whole sum.
        let mut older_q10 = ORDER as i64 / 2;
        for (&s_q14, &a_q12) in window.iter().zip(a_q12_older) {
            older_q10 += (i64::from(s_q14) * i64::from(a_q12)) >> 16;
        }
        let newest_q10 = silk_smulwb(newest_q14, i32::from(a_q12_newest[0]));
        let lpc_pred_q10 = (older_q10 as i32).wrapping_add(newest_q10);

        /* Add prediction to LPC excitation */
        newest_q14 = res_q14.saturating_add(silk_lshift_sat32(lpc_pred_q10, 4));
        window[ORDER] = newest_q14;

        /* Scale with gain */
        *xq = silk_sat16(silk_rshift_round(silk_smulww(newest_q14, gain_q10), 8)) as i16;
    }
}

///
/// Core decoder. Performs inverse NSQ operation LTP + LPC
///
/// ```text
/// ps_dec                        I/O   Decoder state
/// ps_dec_ctrl                    I     Decoder control
/// xq[]                         O     Decoded speech
/// pulses[ MAX_FRAME_LENGTH ]   I     Pulse signal
/// arch                         I     Run-time architecture
/// ```
/// Upstream C: silk/decode_core.c:silk_decode_core
#[inline]
pub(crate) fn silk_decode_core(
    ps_dec: &mut silk_decoder_state,
    ps_dec_ctrl: &mut silk_decoder_control,
    xq: &mut [i16],
    pulses: &[i16],
) {
    // Only voiced subframes use the long-term prediction buffers, including the first two after a
    // loss in voiced speech.
    let is_voiced = i32::from(ps_dec.indices.signal_type) == TYPE_VOICED
        || ps_dec.loss_cnt != 0 && ps_dec.prev_signal_type == TYPE_VOICED;
    // Max sizes: ltp_mem_length=320, frame_length=320, subfr_length=80
    let mut ltp_buffers;
    let (s_ltp, s_ltp_q15): (&mut [i16], &mut [i32]) = if is_voiced {
        ltp_buffers = ([0i16; MAX_FRAME_LENGTH], [0i32; 2 * MAX_FRAME_LENGTH]);
        (&mut ltp_buffers.0, &mut ltp_buffers.1)
    } else {
        (&mut [], &mut [])
    };
    let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut s_lpc_q14 = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];

    let offset_q10 = i32::from(
        SILK_QUANTIZATION_OFFSETS_Q10[(i32::from(ps_dec.indices.signal_type) >> 1) as usize]
            [ps_dec.indices.quant_offset_type as usize],
    );

    let nlsf_interpolation_flag = if i32::from(ps_dec.indices.nlsfinterp_coef_q2) < (1) << 2 {
        1
    } else {
        0
    };

    /* Decode excitation */
    let mut rand_seed = i32::from(ps_dec.indices.seed);
    let mut _i = 0;
    while _i < ps_dec.frame_length {
        rand_seed = silk_rand(rand_seed);
        ps_dec.exc_q14[_i] = i32::from(pulses[_i]) << 14;
        if ps_dec.exc_q14[_i] > 0 {
            ps_dec.exc_q14[_i] -= QUANT_LEVEL_ADJUST_Q10 << 4;
        } else if ps_dec.exc_q14[_i] < 0 {
            ps_dec.exc_q14[_i] += QUANT_LEVEL_ADJUST_Q10 << 4;
        }
        ps_dec.exc_q14[_i] += offset_q10 << 4;
        if rand_seed < 0 {
            ps_dec.exc_q14[_i] = -ps_dec.exc_q14[_i];
        }
        rand_seed = rand_seed.wrapping_add(i32::from(pulses[_i]));
        _i += 1;
    }

    /* Copy LPC state */
    s_lpc_q14[..MAX_LPC_ORDER].copy_from_slice(&ps_dec.s_lpc_q14_buf);

    let mut pexc_q14 = ps_dec.exc_q14.as_mut_slice();
    // let mut pxq = xq;
    let mut s_ltp_buf_idx = ps_dec.ltp_mem_length;
    /* Loop over subframes */
    let mut k = 0;
    while k < ps_dec.nb_subfr {
        let mut pres_q14 = res_q14.as_mut_slice();
        let a_q12 = &ps_dec_ctrl.pred_coef_q12[k >> 1][..ps_dec.lpc_order];

        let b_q14 = &mut ps_dec_ctrl.ltpcoef_q14[k * LTP_ORDER..];
        let mut signal_type = i32::from(ps_dec.indices.signal_type);

        let gain_q10 = ps_dec_ctrl.gains_q16[k] >> 6;
        let mut inv_gain_q31 = silk_inverse32_varq(ps_dec_ctrl.gains_q16[k], 47);

        /* Calculate gain adjustment factor */
        let gain_adj_q16 = if ps_dec_ctrl.gains_q16[k] != ps_dec.prev_gain_q16 {
            let gain_adj_q16 = silk_div32_varq(ps_dec.prev_gain_q16, ps_dec_ctrl.gains_q16[k], 16);

            /* Scale short term state */
            for val in s_lpc_q14[..MAX_LPC_ORDER].iter_mut() {
                *val = silk_smulww(gain_adj_q16, *val);
            }

            gain_adj_q16
        } else {
            1 << 16
        };

        /* Save inv_gain */
        debug_assert!(inv_gain_q31 != 0);
        ps_dec.prev_gain_q16 = ps_dec_ctrl.gains_q16[k];

        /* Avoid abrupt transition from voiced PLC to unvoiced normal decoding */
        if ps_dec.loss_cnt != 0
            && ps_dec.prev_signal_type == TYPE_VOICED
            && i32::from(ps_dec.indices.signal_type) != TYPE_VOICED
            && k < MAX_NB_SUBFR / 2
        {
            b_q14[..LTP_ORDER].fill(0);
            b_q14[LTP_ORDER / 2] = SILK_FIX_CONST!(0.25, 14) as i16;

            signal_type = TYPE_VOICED;
            ps_dec_ctrl.pitch_l[k] = ps_dec.lag_prev;
        }

        let mut lag = 0;
        if signal_type == TYPE_VOICED {
            /* Voiced */
            lag = ps_dec_ctrl.pitch_l[k] as usize;

            /* Re-whitening */
            if k == 0 || k == 2 && nlsf_interpolation_flag != 0 {
                /* Rewhiten with new a coefs */
                let start_idx = ps_dec.ltp_mem_length - lag - ps_dec.lpc_order - LTP_ORDER / 2;
                debug_assert!(start_idx > 0);

                if k == 2 {
                    ps_dec.out_buf[ps_dec.ltp_mem_length..][..2 * ps_dec.subfr_length]
                        .copy_from_slice(&xq[..2 * ps_dec.subfr_length]);
                }

                silk_lpc_analysis_filter(
                    &mut s_ltp[start_idx..ps_dec.ltp_mem_length],
                    &ps_dec.out_buf[start_idx + k * ps_dec.subfr_length..]
                        [..(ps_dec.ltp_mem_length - start_idx)],
                    a_q12,
                );

                /* After rewhitening the LTP state is unscaled */
                if k == 0 {
                    /* Do LTP downscaling to reduce inter-packet dependency */
                    inv_gain_q31 = silk_smulwb(inv_gain_q31, ps_dec_ctrl.ltp_scale_q14) << 2;
                }
                let mut _i = 0;
                while _i < lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - _i - 1] = silk_smulwb(
                        inv_gain_q31,
                        i32::from(s_ltp[ps_dec.ltp_mem_length - _i - 1]),
                    );
                    _i += 1;
                }
                /* Update LTP state when Gain changes */
            } else if gain_adj_q16 != (1) << 16 {
                let mut _i = 0;
                while _i < lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - _i - 1] =
                        silk_smulww(gain_adj_q16, s_ltp_q15[s_ltp_buf_idx - _i - 1]);
                    _i += 1;
                }
            }
        }

        /* Long-term prediction */
        if signal_type == TYPE_VOICED {
            let mut b_q14_oldest_first = [0i16; LTP_ORDER];
            b_q14_oldest_first.copy_from_slice(&b_q14[..LTP_ORDER]);
            b_q14_oldest_first.reverse();

            for (pres_q14, &exc_q14) in pres_q14.iter_mut().zip(&pexc_q14[..ps_dec.subfr_length]) {
                let window = &s_ltp_q15[s_ltp_buf_idx - lag - LTP_ORDER / 2..][..LTP_ORDER];
                /* Avoids introducing a bias because silk_smlawb() always rounds to -inf */
                let mut ltp_pred_q13 = 2;
                for (&s_q15, &b_q14) in window.iter().zip(&b_q14_oldest_first) {
                    ltp_pred_q13 = silk_smlawb(ltp_pred_q13, s_q15, i32::from(b_q14));
                }

                /* Generate LPC excitation */
                *pres_q14 = exc_q14 + (ltp_pred_q13 << 1);

                /* Update states */
                s_ltp_q15[s_ltp_buf_idx] = *pres_q14 << 1;
                s_ltp_buf_idx += 1;
            }
        } else {
            pres_q14 = pexc_q14;
        }

        debug_assert!(ps_dec.lpc_order == 10 || ps_dec.lpc_order == 16);
        let synthesize = match ps_dec.lpc_order {
            10 => synthesize_speech::<10>,
            _ => synthesize_speech::<16>,
        };
        synthesize(
            &mut s_lpc_q14,
            &pres_q14[..ps_dec.subfr_length],
            a_q12,
            gain_q10,
            &mut xq[k * ps_dec.subfr_length..][..ps_dec.subfr_length],
        );

        /* Update LPC filter state */
        s_lpc_q14.copy_within(ps_dec.subfr_length..ps_dec.subfr_length + MAX_LPC_ORDER, 0);
        pexc_q14 = &mut pexc_q14[ps_dec.subfr_length..];
        // pxq = &mut pxq[ps_dec.subfr_length..];
        k += 1;
    }

    /* Save LPC state */
    ps_dec
        .s_lpc_q14_buf
        .copy_from_slice(&s_lpc_q14[..MAX_LPC_ORDER]);
}
