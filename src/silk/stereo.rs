//! Prediction of the side channel from the mid channel.
//!
//! Upstream C: `silk/stereo_LR_to_MS.c`
//! Upstream C: `silk/stereo_MS_to_LR.c`
//! Upstream C: `silk/stereo_find_predictor.c`
//! Upstream C: `silk/stereo_quant_pred.c`
//! Upstream C: `silk/stereo_encode_pred.c`
//! Upstream C: `silk/stereo_decode_pred.c`

use std::iter;

use crate::{
    celt::{
        entdec::{EcDec, ec_dec_icdf},
        entenc::{EcEnc, ec_enc_icdf},
    },
    silk::{
        constants::{
            LA_SHAPE_MS, MAX_FRAME_LENGTH, STEREO_INTERP_LEN_MS, STEREO_QUANT_SUB_STEPS,
            STEREO_QUANT_TAB_SIZE,
        },
        energy::{inner_prod_aligned_scale, sum_sqr_shift},
        fixed_point::{
            div32_varq, fix_const, rshift_round, sat16, smlawb, smulbb, smulwb, sqrt_approx,
        },
    },
};

const STEREO_PRED_QUANT_Q13: [i16; 16] = [
    -13732, -10050, -8266, -7526, -6500, -5000, -2950, -820, 820, 2950, 5000, 6500, 7526, 8266,
    10050, 13732,
];

const STEREO_PRED_JOINT_ICDF: [u8; 25] = [
    249, 247, 246, 245, 244, 234, 210, 202, 201, 200, 197, 174, 82, 59, 56, 55, 54, 46, 22, 12, 11,
    10, 9, 7, 0,
];

const STEREO_ONLY_CODE_MID_ICDF: [u8; 2] = [64, 0];
const UNIFORM3_ICDF: [u8; 3] = [171, 85, 0];
const UNIFORM5_ICDF: [u8; 5] = [205, 154, 102, 51, 0];

/// Upstream C: silk/structs.h:stereo_enc_state
#[derive(Copy, Clone, derive_more::Debug, Default)]
#[repr(C)]
pub(crate) struct StereoEncoderState {
    pub pred_prev_q13: [i16; 2],
    #[debug(skip)]
    pub s_mid: [i16; 2],
    #[debug(skip)]
    pub s_side: [i16; 2],
    pub mid_side_amp_q0: [i32; 4],
    pub smth_width_q14: i16,
    pub width_prev_q14: i16,
    pub silent_side_len: i16,
    pub pred_ix: [[[i8; 3]; 2]; 3],
    pub mid_only_flags: [i8; 3],
}

impl StereoEncoderState {
    ///
    /// `x1` and `x2` are slices starting 2 samples before the frame data
    /// (_i.e., they include 2 history samples at index 0..1, frame at 2..frame_length+1).
    /// Total length must be `frame_length + 2`.
    /// Upstream C: silk/stereo_LR_to_MS.c:silk_stereo_LR_to_MS
    #[inline(never)] // Out of line, as in C, so mono encodes do not carry its buffers.
    pub(crate) fn convert_to_mid_side(
        &mut self,
        x1: &mut [i16],
        x2: &mut [i16],
        frame_idx: usize,
        mid_side_rates_bps: &mut [i32],
        mut total_rate_bps: i32,
        prev_speech_act_q8: i32,
        to_mono: i32,
        fs_khz: i32,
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
            side[n as usize] =
                ((diff >> 1) + (diff & 1)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            n += 1;
        }

        // Copy state history into the beginning of mid/side (first 2 samples),
        // then save the last 2 samples of mid/side into state for next frame.
        // mid = x1, so we work on x1 directly
        x1[..2].copy_from_slice(&self.s_mid);
        side[..2].copy_from_slice(&self.s_side);
        self.s_mid
            .copy_from_slice(&x1[frame_length as usize..frame_length as usize + 2]);
        self.s_side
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
        let is10ms_frame: i32 = i32::from(frame_length == 10 * fs_khz);
        smooth_coef_q16 = if is10ms_frame != 0 {
            (0.01f64 / 2_f64 * f64::from((1) << 16) + 0.5f64) as i32
        } else {
            (0.01f64 * f64::from((1) << 16) + 0.5f64) as i32
        };
        smooth_coef_q16 = ((i64::from(
            i32::from(prev_speech_act_q8 as i16) * i32::from(prev_speech_act_q8 as i16),
        ) * i64::from(smooth_coef_q16 as i16))
            >> 16) as i32;
        pred_q13[0_usize] = find_predictor(
            &mut lp_ratio_q14,
            lp_mid,
            lp_side,
            &mut (&mut self.mid_side_amp_q0)[0..2],
            frame_length,
            smooth_coef_q16,
        );
        pred_q13[1_usize] = find_predictor(
            &mut hp_ratio_q14,
            hp_mid,
            hp_side,
            &mut (&mut self.mid_side_amp_q0)[2..4],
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
        let min_mid_rate_bps: i32 = 2000 + i32::from(fs_khz as i16) * 600;
        let frac_3_q16: i32 = 3 * frac_q16;
        mid_side_rates_bps[0] = div32_varq(
            total_rate_bps,
            ((i64::from(8 + 5) * ((1) << 16)) as f64 + 0.5f64) as i32 + frac_3_q16,
            16 + 3,
        );
        if mid_side_rates_bps[0] < min_mid_rate_bps {
            mid_side_rates_bps[0] = min_mid_rate_bps;
            mid_side_rates_bps[1] = total_rate_bps - mid_side_rates_bps[0];
            width_q14 = div32_varq(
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
        self.smth_width_q14 = (i64::from(self.smth_width_q14)
            + ((i64::from(width_q14 - i32::from(self.smth_width_q14))
                * i64::from(smooth_coef_q16 as i16))
                >> 16)) as i32 as i16;
        self.mid_only_flags[frame_idx] = 0;
        if to_mono != 0 {
            width_q14 = 0;
            pred_q13[0_usize] = 0;
            pred_q13[1_usize] = 0;
            quant_pred(&mut pred_q13, &mut self.pred_ix[frame_idx]);
        } else if i32::from(self.width_prev_q14) == 0
            && (8 * total_rate_bps < 13 * min_mid_rate_bps
                || (((i64::from(frac_q16) * i64::from(self.smth_width_q14)) >> 16) as i32)
                    < (0.05f64 * f64::from((1) << 14) + 0.5f64) as i32)
        {
            pred_q13[0_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
            pred_q13[1_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
            quant_pred(&mut pred_q13, &mut self.pred_ix[frame_idx]);
            width_q14 = 0;
            pred_q13[0_usize] = 0;
            pred_q13[1_usize] = 0;
            mid_side_rates_bps[0] = total_rate_bps;
            mid_side_rates_bps[1] = 0;
            self.mid_only_flags[frame_idx] = 1;
        } else if i32::from(self.width_prev_q14) != 0
            && (8 * total_rate_bps < 11 * min_mid_rate_bps
                || (((i64::from(frac_q16) * i64::from(self.smth_width_q14)) >> 16) as i32)
                    < (0.02f64 * f64::from((1) << 14) + 0.5f64) as i32)
        {
            pred_q13[0_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
            pred_q13[1_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
            quant_pred(&mut pred_q13, &mut self.pred_ix[frame_idx]);
            width_q14 = 0;
            pred_q13[0_usize] = 0;
            pred_q13[1_usize] = 0;
        } else if i32::from(self.smth_width_q14) > (0.95f64 * f64::from((1) << 14) + 0.5f64) as i32
        {
            quant_pred(&mut pred_q13, &mut self.pred_ix[frame_idx]);
            width_q14 = (f64::from((1) << 14) + 0.5f64) as i32;
        } else {
            pred_q13[0_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[0_usize] as i16)) >> 14;
            pred_q13[1_usize] =
                (i32::from(self.smth_width_q14) * i32::from(pred_q13[1_usize] as i16)) >> 14;
            quant_pred(&mut pred_q13, &mut self.pred_ix[frame_idx]);
            width_q14 = i32::from(self.smth_width_q14);
        }
        if i32::from(self.mid_only_flags[frame_idx]) == 1 {
            self.silent_side_len = (i32::from(self.silent_side_len)
                + (frame_length - STEREO_INTERP_LEN_MS as i32 * fs_khz))
                as i16;
            if i32::from(self.silent_side_len) < LA_SHAPE_MS * fs_khz {
                self.mid_only_flags[frame_idx] = 0;
            } else {
                self.silent_side_len = 10000;
            }
        } else {
            self.silent_side_len = 0;
        }
        if i32::from(self.mid_only_flags[frame_idx]) == 0 && mid_side_rates_bps[1] < 1 {
            mid_side_rates_bps[1] = 1;
            mid_side_rates_bps[0] = (total_rate_bps - mid_side_rates_bps[1]).max(1);
        }
        pred0_q13 = -i32::from(self.pred_prev_q13[0_usize]);
        pred1_q13 = -i32::from(self.pred_prev_q13[1_usize]);
        w_q24 = ((self.width_prev_q14 as u32) << 10) as i32;
        let denom_q16: i32 = ((1) << 16) / (8 * fs_khz);
        let delta0_q13: i32 =
            -((((i32::from((pred_q13[0_usize] - i32::from(self.pred_prev_q13[0_usize])) as i16)
                * i32::from(denom_q16 as i16))
                >> (16 - 1))
                + 1)
                >> 1);
        let delta1_q13: i32 =
            -((((i32::from((pred_q13[1_usize] - i32::from(self.pred_prev_q13[1_usize])) as i16)
                * i32::from(denom_q16 as i16))
                >> (16 - 1))
                + 1)
                >> 1);
        let deltaw_q24: i32 = ((((i64::from(width_q14 - i32::from(self.width_prev_q14))
            * i64::from(denom_q16 as i16))
            >> 16) as i32 as u32)
            << 10) as i32;

        // Interpolation loop: reconstruct x2 (side channel) from mid and side
        // mid = x1 (in-place), x2 is overwritten with the reconstructed side signal
        n = 0;
        while n < STEREO_INTERP_LEN_MS as i32 * fs_khz {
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
            x2[(n + 1) as usize] = (((sum >> (8 - 1)) + 1) >> 1)
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                as i16;
            n += 1;
        }
        pred0_q13 = -pred_q13[0_usize];
        pred1_q13 = -pred_q13[1_usize];
        w_q24 = ((width_q14 as u32) << 10) as i32;
        n = STEREO_INTERP_LEN_MS as i32 * fs_khz;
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
            x2[(n + 1) as usize] = (((sum >> (8 - 1)) + 1) >> 1)
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                as i16;
            n += 1;
        }
        self.pred_prev_q13[0_usize] = pred_q13[0_usize] as i16;
        self.pred_prev_q13[1_usize] = pred_q13[1_usize] as i16;
        self.width_prev_q14 = width_q14 as i16;
    }
}

/// Upstream C: silk/structs.h:stereo_dec_state
#[derive(Copy, Clone, derive_more::Debug, Default)]
#[repr(C)]
pub(crate) struct StereoDecoderState {
    pub pred_prev_q13: [i16; 2],
    #[debug(skip)]
    pub s_mid: [i16; 2],
    #[debug(skip)]
    pub s_side: [i16; 2],
}

impl StereoDecoderState {
    /// Convert adaptive Mid/Side representation to Left/Right stereo signal
    ///
    /// ```text
    /// state          I/O   State
    /// x1[]           I/O   Left input signal, becomes mid signal
    /// x2[]           I/O   Right input signal, becomes side signal
    /// pred_q13[]     I     Predictors
    /// fs_khz         I     Samples rate (kHz)
    /// frame_length   I     Number of samples
    /// ```
    /// Upstream C: silk/stereo_MS_to_LR.c:silk_stereo_MS_to_LR
    pub(crate) fn convert_to_left_right(
        &mut self,
        x1: &mut [i16],
        x2: &mut [i16],
        pred_q13: &[i32; 2],
        fs_khz: usize,
        frame_length: i32,
    ) {
        let frame_length = frame_length as usize;

        assert_eq!(x1.len(), x2.len());
        assert_eq!(x1.len(), frame_length + 2);
        assert!(STEREO_INTERP_LEN_MS * fs_khz <= frame_length);

        /* Buffering */
        x1[..2].copy_from_slice(&self.s_mid);
        x2[..2].copy_from_slice(&self.s_side);

        self.s_mid[..2].copy_from_slice(&x1[frame_length..]);
        self.s_side[..2].copy_from_slice(&x2[frame_length..]);

        /* Interpolate predictors and add prediction to side channel */
        let mut pred0_q13 = i32::from(self.pred_prev_q13[0]);
        let mut pred1_q13 = i32::from(self.pred_prev_q13[1]);
        let denom_q16 = ((1) << 16) / (8 * fs_khz) as i32;
        let delta0_q13 = rshift_round(
            smulbb(pred_q13[0] - i32::from(self.pred_prev_q13[0]), denom_q16),
            16,
        );
        let delta1_q13 = rshift_round(
            smulbb(pred_q13[1] - i32::from(self.pred_prev_q13[1]), denom_q16),
            16,
        );

        let predict_side = |side: &mut i16, mid: &[i16], pred0_q13: i32, pred1_q13: i32| {
            let sum = (i32::from(mid[0]) + i32::from(mid[2]) + (i32::from(mid[1]) << 1)) << 9; /* Q11 */
            let sum = smlawb(i32::from(*side) << 8, sum, pred0_q13); /* Q8  */
            let sum = smlawb(sum, i32::from(mid[1]) << 11, pred1_q13); /* Q8  */
            *side = sat16(rshift_round(sum, 8)) as i16;
        };
        let interp_length = STEREO_INTERP_LEN_MS * fs_khz;
        let (interp_side, side) = x2[1..=frame_length].split_at_mut(interp_length);
        for (side, mid) in interp_side.iter_mut().zip(x1.windows(3)) {
            pred0_q13 += delta0_q13;
            pred1_q13 += delta1_q13;
            predict_side(side, mid, pred0_q13, pred1_q13);
        }
        for (side, mid) in side.iter_mut().zip(x1[interp_length..].windows(3)) {
            predict_side(side, mid, pred_q13[0], pred_q13[1]);
        }
        self.pred_prev_q13[0] = pred_q13[0] as i16;
        self.pred_prev_q13[1] = pred_q13[1] as i16;

        /* Convert to left/right signals */
        for (x1, x2) in iter::zip(&mut x1[1..=frame_length], &mut x2[1..=frame_length]) {
            let (mid, side) = (*x1, *x2);
            *x1 = mid.saturating_add(side);
            *x2 = mid.saturating_sub(side);
        }
    }
}

/// Upstream C: silk/stereo_find_predictor.c:silk_stereo_find_predictor
fn find_predictor(
    ratio_q14: &mut i32,
    x: &[i16],
    y: &[i16],
    mid_res_amp_q0: &mut [i32],
    length: i32,
    mut smooth_coef_q16: i32,
) -> i32 {
    let mut scale: i32;
    let mut scale1: i32 = 0;
    let mut scale2: i32 = 0;
    let mut nrgx: i32 = 0;
    let mut nrgy: i32 = 0;

    let mut pred_q13: i32;

    sum_sqr_shift(&mut nrgx, &mut scale1, &x[..length as usize]);
    sum_sqr_shift(&mut nrgy, &mut scale2, &y[..length as usize]);
    scale = scale1.max(scale2);
    scale = scale + (scale & 1);
    nrgy >>= scale - scale2;
    nrgx >>= scale - scale1;
    nrgx = nrgx.max(1);
    let corr: i32 =
        inner_prod_aligned_scale(&x[..length as usize], &y[..length as usize], scale, length);
    pred_q13 = div32_varq(corr, nrgx, 13);
    pred_q13 = pred_q13.clamp(-((1) << 14), (1) << 14);
    let pred2_q10: i32 = ((i64::from(pred_q13) * i64::from(pred_q13 as i16)) >> 16) as i32;
    smooth_coef_q16 = smooth_coef_q16.max(if pred2_q10 > 0 { pred2_q10 } else { -pred2_q10 });
    scale >>= 1;
    mid_res_amp_q0[0] = (i64::from(mid_res_amp_q0[0])
        + ((i64::from(((sqrt_approx(nrgx) as u32) << scale) as i32 - mid_res_amp_q0[0])
            * i64::from(smooth_coef_q16 as i16))
            >> 16)) as i32;
    nrgy -=
        ((((i64::from(corr) * i64::from(pred_q13 as i16)) >> 16) as i32 as u32) << (3 + 1)) as i32;
    nrgy += ((((i64::from(nrgx) * i64::from(pred2_q10 as i16)) >> 16) as i32 as u32) << 6) as i32;
    mid_res_amp_q0[1] = (i64::from(mid_res_amp_q0[1])
        + ((i64::from(((sqrt_approx(nrgy) as u32) << scale) as i32 - mid_res_amp_q0[1])
            * i64::from(smooth_coef_q16 as i16))
            >> 16)) as i32;
    *ratio_q14 = div32_varq(
        mid_res_amp_q0[1],
        if mid_res_amp_q0[0] > 1 {
            mid_res_amp_q0[0]
        } else {
            1
        },
        14,
    );
    *ratio_q14 = (*ratio_q14).clamp(0, 32767);
    pred_q13
}

/// Upstream C: silk/stereo_quant_pred.c:silk_stereo_quant_pred
fn quant_pred(pred_q13: &mut [i32], ix: &mut [[i8; 3]]) {
    let mut _i: i32;
    let mut j: i32;
    let mut n: i32;
    let mut low_q13: i32;
    let mut step_q13: i32;
    let mut lvl_q13: i32;
    let mut err_min_q13: i32;
    let mut err_q13: i32;
    let mut quant_pred_q13: i32 = 0;
    n = 0;
    while n < 2 {
        err_min_q13 = i32::MAX;
        _i = 0;
        's_18: while _i < STEREO_QUANT_TAB_SIZE - 1 {
            low_q13 = i32::from(STEREO_PRED_QUANT_Q13[_i as usize]);
            step_q13 = ((i64::from(i32::from(STEREO_PRED_QUANT_Q13[(_i + 1) as usize]) - low_q13)
                * i64::from((0.5f64 / 5_f64 * f64::from((1) << 16) + 0.5f64) as i32 as i16))
                >> 16) as i32;
            j = 0;
            while j < STEREO_QUANT_SUB_STEPS {
                lvl_q13 = low_q13 + i32::from(step_q13 as i16) * i32::from((2 * j + 1) as i16);
                err_q13 = if pred_q13[n as usize] - lvl_q13 > 0 {
                    pred_q13[n as usize] - lvl_q13
                } else {
                    -(pred_q13[n as usize] - lvl_q13)
                };
                if err_q13 >= err_min_q13 {
                    break 's_18;
                }
                err_min_q13 = err_q13;
                quant_pred_q13 = lvl_q13;
                ix[n as usize][0_usize] = _i as i8;
                ix[n as usize][1_usize] = j as i8;
                j += 1;
            }
            _i += 1;
        }
        ix[n as usize][2_usize] = (i32::from(ix[n as usize][0_usize]) / 3) as i8;
        ix[n as usize][0_usize] =
            (i32::from(ix[n as usize][0_usize]) - i32::from(ix[n as usize][2_usize]) * 3) as i8;
        pred_q13[n as usize] = quant_pred_q13;
        n += 1;
    }
    pred_q13[0] -= pred_q13[1];
}

/// Upstream C: silk/stereo_encode_pred.c:silk_stereo_encode_pred
pub(crate) fn encode_pred(ps_range_enc: &mut EcEnc<'_>, ix: &[[i8; 3]]) {
    let mut n: i32;
    n = 5 * i32::from(ix[0][2_usize]) + i32::from(ix[1][2_usize]);
    debug_assert!(n < 25);
    ec_enc_icdf(ps_range_enc, n, &STEREO_PRED_JOINT_ICDF, 8);
    n = 0;
    while n < 2 {
        debug_assert!(i32::from(ix[n as usize][0_usize]) < 3);
        debug_assert!(i32::from(ix[n as usize][1_usize]) < 5);
        ec_enc_icdf(
            ps_range_enc,
            i32::from(ix[n as usize][0_usize]),
            &UNIFORM3_ICDF,
            8,
        );
        ec_enc_icdf(
            ps_range_enc,
            i32::from(ix[n as usize][1_usize]),
            &UNIFORM5_ICDF,
            8,
        );
        n += 1;
    }
}

/// Upstream C: silk/stereo_encode_pred.c:silk_stereo_encode_mid_only
pub(crate) fn encode_mid_only(ps_range_enc: &mut EcEnc<'_>, mid_only_flag: i8) {
    ec_enc_icdf(
        ps_range_enc,
        i32::from(mid_only_flag),
        &STEREO_ONLY_CODE_MID_ICDF,
        8,
    );
}

/// Decode mid/side predictors
///
/// ```text
/// ps_range_dec    I/O   Compressor data structure
/// pred_q13[]    O     Predictors
/// ```
///
/// Upstream C: silk/stereo_decode_pred.c:silk_stereo_decode_pred
pub(crate) fn decode_pred(ps_range_dec: &mut EcDec<'_>, pred_q13: &mut [i32; 2]) {
    let n = ec_dec_icdf(ps_range_dec, &STEREO_PRED_JOINT_ICDF, 8) as usize;

    let mut ix: [[usize; 3]; 2] = [[0; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];

    /* Entropy decoding */
    let mut n = 0;
    while n < 2 {
        ix[n][0] = ec_dec_icdf(ps_range_dec, &UNIFORM3_ICDF, 8) as usize;
        ix[n][1] = ec_dec_icdf(ps_range_dec, &UNIFORM5_ICDF, 8) as usize;
        n += 1;
    }

    /* Dequantize */
    let mut n = 0;
    while n < 2 {
        ix[n][0] += 3 * ix[n][2];
        let low_q13 = i32::from(STEREO_PRED_QUANT_Q13[ix[n][0]]);
        let step_q13 = smulwb(
            i32::from(STEREO_PRED_QUANT_Q13[ix[n][0] + 1]) - low_q13,
            fix_const!(0.5 / f64::from(STEREO_QUANT_SUB_STEPS), 16),
        );

        pred_q13[n] = low_q13 + i32::from(step_q13 as i16) * i32::from((2 * ix[n][1] + 1) as i16);
        n += 1;
    }

    /* Subtract second from first predictor (helps when actually applying these) */
    pred_q13[0] -= pred_q13[1];
}

/// Decode mid-only flag
///
/// ```text
/// ps_range_dec        I/O   Compressor data structure
/// decode_only_mid   O     Flag that only mid channel has been coded
/// ```
///
/// Upstream C: silk/stereo_decode_pred.c:silk_stereo_decode_mid_only
pub(crate) fn decode_mid_only(ps_range_dec: &mut EcDec<'_>, decode_only_mid: &mut bool) {
    /* Decode flag that only mid channel is coded */
    *decode_only_mid = ec_dec_icdf(ps_range_dec, &STEREO_ONLY_CODE_MID_ICDF, 8) != 0;
}
