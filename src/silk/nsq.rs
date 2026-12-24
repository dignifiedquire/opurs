//! Noise shaping quantizer.
//!
//! Upstream C: `silk/NSQ.c`

use crate::{
    arch::Arch,
    silk::{
        constants::{
            HARM_SHAPE_FIR_TAPS, LTP_ORDER, MAX_LPC_ORDER, MAX_SHAPE_LPC_ORDER, NSQ_LPC_BUF_LENGTH,
            TYPE_VOICED,
        },
        fixed_point::{div32_varq, inverse32_varq, rand},
        indices::{QUANTIZATION_OFFSETS_Q10, SideInfoIndices},
        lpc::lpc_analysis_filter,
    },
};

/// Read-only config fields needed by the NSQ quantization pipeline.
/// Extracted from `CommonEncoderState` to avoid borrow conflicts when
/// the caller also needs mutable access to `indices`, `nsq`, and `pulses`.
#[derive(Copy, Clone, Debug)]
pub struct NsqConfig {
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub predict_lpc_order: i32,
    pub shaping_lpc_order: i32,
    pub n_states_delayed_decision: i32,
    pub warping_q16: i32,
    pub arch: Arch,
}

/// Upstream C: silk/structs.h:silk_nsq_state
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub struct NsqState {
    #[debug(skip)]
    pub xq: [i16; 640],
    #[debug(skip)]
    pub s_ltp_shp_q14: [i32; 640],
    #[debug(skip)]
    pub s_lpc_q14: [i32; 96],
    #[debug(skip)]
    pub s_ar2_q14: [i32; 24],
    pub s_lf_ar_shp_q14: i32,
    pub s_diff_shp_q14: i32,
    pub lag_prev: i32,
    pub s_ltp_buf_idx: i32,
    pub s_ltp_shp_buf_idx: i32,
    pub rand_seed: i32,
    pub prev_gain_q16: i32,
    pub rewhite_flag: i32,
}

impl NsqState {
    /// Upstream C: silk/NSQ.c:silk_NSQ_c
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    #[cfg_attr(target_arch = "x86_64", inline(never))] // Inlining costs 2 percent at complexity 2.
    pub(crate) fn quantize(
        &mut self,
        ps_enc_c: &NsqConfig,
        ps_indices: &mut SideInfoIndices,
        x16: &[i16],
        pulses: &mut [i8],
        pred_coef_q12: &[i16],
        ltp_coef_q14: &[i16],
        ar_q13: &[i16],
        harm_shape_gain_q14: &[i32],
        tilt_q14: &[i32],
        lf_shp_q14: &[i32],
        gains_q16: &[i32],
        pitch_l: &[i32],
        lambda_q10: i32,
        ltp_scale_q14: i32,
    ) {
        let mut lag: i32;
        let mut start_idx: i32;
        let mut harm_shape_fir_packed_q14: i32;

        self.rand_seed = i32::from(ps_indices.seed);
        lag = self.lag_prev;
        let offset_q10 = i32::from(
            QUANTIZATION_OFFSETS_Q10[(i32::from(ps_indices.signal_type) >> 1) as usize]
                [ps_indices.quant_offset_type as usize],
        );

        let lsf_interpolation_flag: i32 = if i32::from(ps_indices.nlsf_interp_coef_q2) == 4 {
            0
        } else {
            1
        };
        let ltp_mem_len = ps_enc_c.ltp_mem_length;
        let frame_len = ps_enc_c.frame_length;
        let subfr_len = ps_enc_c.subfr_length;

        // ltp_mem_len + frame_len max: 320 + 320 = 640
        const MAX_LTP_FRAME: usize = 640;
        debug_assert!(ltp_mem_len + frame_len <= MAX_LTP_FRAME);
        let mut s_ltp_q15 = [0i32; MAX_LTP_FRAME];
        let mut s_ltp = [0i16; MAX_LTP_FRAME];
        // subfr_len max: MAX_SUB_FRAME_LENGTH = 80
        const MAX_SUBFR: usize = 80;
        debug_assert!(subfr_len <= MAX_SUBFR);
        let mut x_sc_q10 = [0i32; MAX_SUBFR];

        self.s_ltp_shp_buf_idx = ltp_mem_len as i32;
        self.s_ltp_buf_idx = ltp_mem_len as i32;
        let mut pxq_off: usize = ltp_mem_len;
        let mut x16_off: usize = 0;
        let mut pulses_off: usize = 0;

        for k in 0..ps_enc_c.nb_subfr as i32 {
            let a_q12_off =
                (((k >> 1) | (1 - lsf_interpolation_flag)) * MAX_LPC_ORDER as i32) as usize;
            let a_q12 = &pred_coef_q12[a_q12_off..a_q12_off + ps_enc_c.predict_lpc_order as usize];
            let b_q14_off = (k * LTP_ORDER as i32) as usize;
            let b_q14 = &ltp_coef_q14[b_q14_off..b_q14_off + LTP_ORDER];
            let ar_shp_off = (k * MAX_SHAPE_LPC_ORDER) as usize;
            let ar_shp_q13 = &ar_q13[ar_shp_off..ar_shp_off + ps_enc_c.shaping_lpc_order as usize];

            harm_shape_fir_packed_q14 = harm_shape_gain_q14[k as usize] >> 2;
            harm_shape_fir_packed_q14 |=
                (((harm_shape_gain_q14[k as usize] >> 1) as u32) << 16) as i32;

            self.rewhite_flag = 0;
            if i32::from(ps_indices.signal_type) == TYPE_VOICED {
                lag = pitch_l[k as usize];
                if k & (3 - ((lsf_interpolation_flag as u32) << 1) as i32) == 0 {
                    start_idx = ltp_mem_len as i32
                        - lag
                        - ps_enc_c.predict_lpc_order
                        - LTP_ORDER as i32 / 2;
                    debug_assert!(start_idx > 0);
                    lpc_analysis_filter(
                        &mut s_ltp[start_idx as usize..ltp_mem_len],
                        &self.xq[(start_idx + k * subfr_len as i32) as usize..]
                            [..(ltp_mem_len - start_idx as usize)],
                        a_q12,
                    );
                    self.rewhite_flag = 1;
                    self.s_ltp_buf_idx = ltp_mem_len as i32;
                }
            }
            self.scale_states(
                ps_enc_c,
                &x16[x16_off..x16_off + subfr_len],
                &mut x_sc_q10,
                &s_ltp,
                &mut s_ltp_q15,
                k,
                ltp_scale_q14,
                gains_q16,
                pitch_l,
                i32::from(ps_indices.signal_type),
            );
            self.quantize_subframe(
                i32::from(ps_indices.signal_type),
                &x_sc_q10,
                &mut pulses[pulses_off..pulses_off + subfr_len],
                pxq_off,
                &mut s_ltp_q15,
                a_q12,
                b_q14,
                ar_shp_q13,
                lag,
                harm_shape_fir_packed_q14,
                tilt_q14[k as usize],
                lf_shp_q14[k as usize],
                gains_q16[k as usize],
                lambda_q10,
                offset_q10,
                subfr_len as i32,
                ps_enc_c.shaping_lpc_order,
                ps_enc_c.predict_lpc_order,
                ps_enc_c.arch,
            );
            x16_off += subfr_len;
            pulses_off += subfr_len;
            pxq_off += subfr_len;
        }
        self.lag_prev = pitch_l[ps_enc_c.nb_subfr - 1];
        self.xq.copy_within(frame_len..frame_len + ltp_mem_len, 0);
        self.s_ltp_shp_q14
            .copy_within(frame_len..frame_len + ltp_mem_len, 0);
    }

    ///
    /// Core noise-shape quantizer inner loop. Processes one subframe of samples.
    /// `xq_off` is the offset into `nsq.xq` where output samples are written.
    /// Upstream C: silk/NSQ.c:silk_noise_shape_quantizer
    #[inline]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn quantize_subframe(
        &mut self,
        signal_type: i32,
        x_sc_q10: &[i32],
        pulses: &mut [i8],
        xq_off: usize,
        s_ltp_q15: &mut [i32],
        a_q12: &[i16],
        b_q14: &[i16],
        ar_shp_q13: &[i16],
        lag: i32,
        harm_shape_fir_packed_q14: i32,
        tilt_q14: i32,
        lf_shp_q14: i32,
        gain_q16: i32,
        lambda_q10: i32,
        offset_q10: i32,
        length: i32,
        shaping_lpc_order: i32,
        predict_lpc_order: i32,
        _arch: Arch,
    ) {
        let mut ltp_pred_q13: i32;
        let mut lpc_pred_q10: i32;
        let mut n_ar_q12: i32;
        let mut n_ltp_q13: i32;
        let mut n_lf_q12: i32;
        let mut r_q10: i32;
        let mut rr_q10: i32;
        let mut q1_q0: i32;
        let mut q1_q10: i32;
        let mut q2_q10: i32;
        let mut rd1_q20: i32;
        let mut rd2_q20: i32;
        let mut exc_q14: i32;
        let mut lpc_exc_q14: i32;
        let mut xq_q14: i32;
        let mut tmp1: i32;
        let mut tmp2: i32;
        let mut s_lf_ar_shp_q14: i32;

        let gain_q10: i32 = gain_q16 >> 6;
        let length = length as usize;

        // shp_lag_ptr starts at s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS/2
        // and advances by 1 each iteration
        let mut shp_lag_idx = (self.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2) as usize;

        // pred_lag_ptr starts at s_ltp_buf_idx - lag + LTP_ORDER/2
        // and advances by 1 each iteration
        let mut pred_lag_idx = (self.s_ltp_buf_idx - lag + LTP_ORDER as i32 / 2) as usize;

        // psLPC_Q14 starts at s_lpc_q14[NSQ_LPC_BUF_LENGTH - 1] and advances.
        // In the original c code, psLPC_Q14 points into the middle of s_lpc_q14
        // and is indexed backwards for prediction and forward for writing.
        // We use an index `lpc_idx` that tracks the "current" position.
        let mut lpc_idx: usize = NSQ_LPC_BUF_LENGTH - 1;

        // Pre-slice to hoist bounds checks out of the hot loop.
        let x_sc_q10 = &x_sc_q10[..length];
        let pulses = &mut pulses[..length];

        for _i in 0..length {
            self.rand_seed = rand(self.rand_seed);

            // LPC prediction: pass slice ending at current position
            lpc_pred_q10 = noise_shape_quantizer_short_prediction(
                &self.s_lpc_q14[..lpc_idx + 1],
                a_q12,
                predict_lpc_order,
                _arch,
            );

            // LTP prediction
            if signal_type == TYPE_VOICED {
                ltp_pred_q13 = 2;
                ltp_pred_q13 = (i64::from(ltp_pred_q13)
                    + ((i64::from(s_ltp_q15[pred_lag_idx]) * i64::from(b_q14[0])) >> 16))
                    as i32;
                ltp_pred_q13 = (i64::from(ltp_pred_q13)
                    + ((i64::from(s_ltp_q15[pred_lag_idx - 1]) * i64::from(b_q14[1])) >> 16))
                    as i32;
                ltp_pred_q13 = (i64::from(ltp_pred_q13)
                    + ((i64::from(s_ltp_q15[pred_lag_idx - 2]) * i64::from(b_q14[2])) >> 16))
                    as i32;
                ltp_pred_q13 = (i64::from(ltp_pred_q13)
                    + ((i64::from(s_ltp_q15[pred_lag_idx - 3]) * i64::from(b_q14[3])) >> 16))
                    as i32;
                ltp_pred_q13 = (i64::from(ltp_pred_q13)
                    + ((i64::from(s_ltp_q15[pred_lag_idx - 4]) * i64::from(b_q14[4])) >> 16))
                    as i32;
                pred_lag_idx += 1;
            } else {
                ltp_pred_q13 = 0;
            }

            // Noise shape feedback
            debug_assert!(shaping_lpc_order & 1 == 0);
            n_ar_q12 = nsq_noise_shape_feedback_loop(
                self.s_diff_shp_q14,
                &mut self.s_ar2_q14,
                ar_shp_q13,
                shaping_lpc_order,
                _arch,
            );

            n_ar_q12 = (i64::from(n_ar_q12)
                + ((i64::from(self.s_lf_ar_shp_q14) * i64::from(tilt_q14 as i16)) >> 16))
                as i32;

            n_lf_q12 = ((i64::from(self.s_ltp_shp_q14[(self.s_ltp_shp_buf_idx - 1) as usize])
                * i64::from(lf_shp_q14 as i16))
                >> 16) as i32;
            n_lf_q12 = (i64::from(n_lf_q12)
                + ((i64::from(self.s_lf_ar_shp_q14) * (i64::from(lf_shp_q14) >> 16)) >> 16))
                as i32;

            debug_assert!(lag > 0 || signal_type != 2);

            tmp1 = (((lpc_pred_q10 as u32) << 2) as i32).wrapping_sub(n_ar_q12);
            tmp1 = tmp1.wrapping_sub(n_lf_q12);
            if lag > 0 {
                n_ltp_q13 = ((i64::from(
                    self.s_ltp_shp_q14[shp_lag_idx]
                        .saturating_add(self.s_ltp_shp_q14[shp_lag_idx - 2]),
                ) * i64::from(harm_shape_fir_packed_q14 as i16))
                    >> 16) as i32;
                n_ltp_q13 = (i64::from(n_ltp_q13)
                    + ((i64::from(self.s_ltp_shp_q14[shp_lag_idx - 1])
                        * (i64::from(harm_shape_fir_packed_q14) >> 16))
                        >> 16)) as i32;
                n_ltp_q13 = ((n_ltp_q13 as u32) << 1) as i32;
                shp_lag_idx += 1;
                tmp2 = ltp_pred_q13 - n_ltp_q13;
                tmp1 = tmp2.wrapping_add(((tmp1 as u32) << 1) as i32);
                tmp1 = if 3 == 1 {
                    (tmp1 >> 1) + (tmp1 & 1)
                } else {
                    ((tmp1 >> (3 - 1)) + 1) >> 1
                };
            } else {
                tmp1 = if 2 == 1 {
                    (tmp1 >> 1) + (tmp1 & 1)
                } else {
                    ((tmp1 >> (2 - 1)) + 1) >> 1
                };
            }

            r_q10 = x_sc_q10[_i] - tmp1;
            if self.rand_seed < 0 {
                r_q10 = -r_q10;
            }
            r_q10 = r_q10.clamp(-((31) << 10), (30) << 10);

            // Quantize
            q1_q10 = r_q10 - offset_q10;
            q1_q0 = q1_q10 >> 10;
            if lambda_q10 > 2048 {
                let rdo_offset: i32 = lambda_q10 / 2 - 512;
                if q1_q10 > rdo_offset {
                    q1_q0 = (q1_q10 - rdo_offset) >> 10;
                } else if q1_q10 < -rdo_offset {
                    q1_q0 = (q1_q10 + rdo_offset) >> 10;
                } else if q1_q10 < 0 {
                    q1_q0 = -1;
                } else {
                    q1_q0 = 0;
                }
            }

            // RD selection
            if q1_q0 > 0 {
                q1_q10 = ((q1_q0 as u32) << 10) as i32 - 80;
                q1_q10 += offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q20 = i32::from(q1_q10 as i16) * i32::from(lambda_q10 as i16);
                rd2_q20 = i32::from(q2_q10 as i16) * i32::from(lambda_q10 as i16);
            } else if q1_q0 == 0 {
                q1_q10 = offset_q10;
                q2_q10 = q1_q10 + (1024 - 80);
                rd1_q20 = i32::from(q1_q10 as i16) * i32::from(lambda_q10 as i16);
                rd2_q20 = i32::from(q2_q10 as i16) * i32::from(lambda_q10 as i16);
            } else if q1_q0 == -1 {
                q2_q10 = offset_q10;
                q1_q10 = q2_q10 - (1024 - 80);
                rd1_q20 = i32::from(-q1_q10 as i16) * i32::from(lambda_q10 as i16);
                rd2_q20 = i32::from(q2_q10 as i16) * i32::from(lambda_q10 as i16);
            } else {
                q1_q10 = ((q1_q0 as u32) << 10) as i32 + 80;
                q1_q10 += offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q20 = i32::from(-q1_q10 as i16) * i32::from(lambda_q10 as i16);
                rd2_q20 = i32::from(-q2_q10 as i16) * i32::from(lambda_q10 as i16);
            }
            rr_q10 = r_q10 - q1_q10;
            rd1_q20 += i32::from(rr_q10 as i16) * i32::from(rr_q10 as i16);
            rr_q10 = r_q10 - q2_q10;
            rd2_q20 += i32::from(rr_q10 as i16) * i32::from(rr_q10 as i16);
            if rd2_q20 < rd1_q20 {
                q1_q10 = q2_q10;
            }

            pulses[_i] = (if 10 == 1 {
                (q1_q10 >> 1) + (q1_q10 & 1)
            } else {
                ((q1_q10 >> (10 - 1)) + 1) >> 1
            }) as i8;

            // Excitation
            exc_q14 = ((q1_q10 as u32) << 4) as i32;
            if self.rand_seed < 0 {
                exc_q14 = -exc_q14;
            }
            lpc_exc_q14 = exc_q14 + ((ltp_pred_q13 as u32) << 1) as i32;
            xq_q14 = lpc_exc_q14.wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);

            self.xq[xq_off + _i] = (if (if 8 == 1 {
                (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> 1)
                    + (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 & 1)
            } else {
                ((((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> (8 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 8 == 1 {
                (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> 1)
                    + (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 & 1)
            } else {
                ((((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> (8 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 8 == 1 {
                (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> 1)
                    + (((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 & 1)
            } else {
                ((((i64::from(xq_q14) * i64::from(gain_q10)) >> 16) as i32 >> (8 - 1)) + 1) >> 1
            }) as i16;

            // Update state
            lpc_idx += 1;
            self.s_lpc_q14[lpc_idx] = xq_q14;

            self.s_diff_shp_q14 = xq_q14.wrapping_sub(((x_sc_q10[_i] as u32) << 4) as i32);
            s_lf_ar_shp_q14 = self
                .s_diff_shp_q14
                .wrapping_sub(((n_ar_q12 as u32) << 2) as i32);
            self.s_lf_ar_shp_q14 = s_lf_ar_shp_q14;

            self.s_ltp_shp_q14[self.s_ltp_shp_buf_idx as usize] =
                s_lf_ar_shp_q14.wrapping_sub(((n_lf_q12 as u32) << 2) as i32);
            s_ltp_q15[self.s_ltp_buf_idx as usize] = ((lpc_exc_q14 as u32) << 1) as i32;
            self.s_ltp_shp_buf_idx += 1;
            self.s_ltp_buf_idx += 1;

            self.rand_seed = (self.rand_seed as u32).wrapping_add(pulses[_i] as u32) as i32;
        }

        // Copy last NSQ_LPC_BUF_LENGTH values to the beginning
        self.s_lpc_q14
            .copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
    }

    /// Upstream C: silk/NSQ.c:silk_nsq_scale_states
    #[inline]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn scale_states(
        &mut self,
        ps_enc_c: &NsqConfig,
        x16: &[i16],
        x_sc_q10: &mut [i32],
        s_ltp: &[i16],
        s_ltp_q15: &mut [i32],
        subfr: i32,
        ltp_scale_q14: i32,
        gains_q16: &[i32],
        pitch_l: &[i32],
        signal_type: i32,
    ) {
        let lag = pitch_l[subfr as usize];
        let mut inv_gain_q31 = inverse32_varq(
            if gains_q16[subfr as usize] > 1 {
                gains_q16[subfr as usize]
            } else {
                1
            },
            47,
        );
        let inv_gain_q26 = if 5 == 1 {
            (inv_gain_q31 >> 1) + (inv_gain_q31 & 1)
        } else {
            ((inv_gain_q31 >> (5 - 1)) + 1) >> 1
        };

        for _i in 0..ps_enc_c.subfr_length {
            x_sc_q10[_i] = ((i64::from(x16[_i]) * i64::from(inv_gain_q26)) >> 16) as i32;
        }

        if self.rewhite_flag != 0 {
            if subfr == 0 {
                inv_gain_q31 = ((((i64::from(inv_gain_q31) * i64::from(ltp_scale_q14 as i16)) >> 16)
                    as i32 as u32)
                    << 2) as i32;
            }
            let start = (self.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2) as usize;
            let end = self.s_ltp_buf_idx as usize;
            for _i in start..end {
                s_ltp_q15[_i] = ((i64::from(inv_gain_q31) * i64::from(s_ltp[_i])) >> 16) as i32;
            }
        }

        if gains_q16[subfr as usize] != self.prev_gain_q16 {
            let gain_adj_q16 = div32_varq(self.prev_gain_q16, gains_q16[subfr as usize], 16);

            let shp_start = (self.s_ltp_shp_buf_idx - ps_enc_c.ltp_mem_length as i32) as usize;
            let shp_end = self.s_ltp_shp_buf_idx as usize;
            for _i in shp_start..shp_end {
                self.s_ltp_shp_q14[_i] =
                    ((i64::from(gain_adj_q16) * i64::from(self.s_ltp_shp_q14[_i])) >> 16) as i32;
            }

            if signal_type == TYPE_VOICED && self.rewhite_flag == 0 {
                let start = (self.s_ltp_buf_idx - lag - LTP_ORDER as i32 / 2) as usize;
                let end = self.s_ltp_buf_idx as usize;
                for val in s_ltp_q15[start..end].iter_mut() {
                    *val = ((i64::from(gain_adj_q16) * i64::from(*val)) >> 16) as i32;
                }
            }

            self.s_lf_ar_shp_q14 =
                ((i64::from(gain_adj_q16) * i64::from(self.s_lf_ar_shp_q14)) >> 16) as i32;
            self.s_diff_shp_q14 =
                ((i64::from(gain_adj_q16) * i64::from(self.s_diff_shp_q14)) >> 16) as i32;

            for _i in 0..NSQ_LPC_BUF_LENGTH {
                self.s_lpc_q14[_i] =
                    ((i64::from(gain_adj_q16) * i64::from(self.s_lpc_q14[_i])) >> 16) as i32;
            }
            for _i in 0..MAX_SHAPE_LPC_ORDER as usize {
                self.s_ar2_q14[_i] =
                    ((i64::from(gain_adj_q16) * i64::from(self.s_ar2_q14[_i])) >> 16) as i32;
            }

            self.prev_gain_q16 = gains_q16[subfr as usize];
        }
    }
}

impl Default for NsqState {
    fn default() -> Self {
        Self {
            xq: [0; 640],
            s_ltp_shp_q14: [0; 640],
            s_lpc_q14: [0; 96],
            s_ar2_q14: [0; 24],
            s_lf_ar_shp_q14: 0,
            s_diff_shp_q14: 0,
            lag_prev: 0,
            s_ltp_buf_idx: 0,
            s_ltp_shp_buf_idx: 0,
            rand_seed: 0,
            prev_gain_q16: 0,
            rewhite_flag: 0,
        }
    }
}

///
/// Short-term prediction using LPC coefficients. `buf32` is indexed as
/// `buf32[pos], buf32[pos-1], ..., buf32[pos-order+1]` and `coef16` has
/// `order` entries. Here we take `buf32` as a slice ending at `pos+1`
/// (_i.e. the element at `buf32[buf32.len()-1]` is `buf32[pos]`).
/// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction_c
#[inline(always)]
#[must_use]
pub fn noise_shape_quantizer_short_prediction_scalar(
    buf32: &[i32],
    coef16: &[i16],
    order: i32,
) -> i32 {
    // buf32 is indexed backwards from the end: buf32[len-1] = pos, buf32[len-2] = pos-1, etc.
    // Pre-slice to the last 10 elements to hoist bounds checks.
    let b = buf32.len();
    let buf = &buf32[b - 10..];
    let coef = &coef16[..10];
    let mut out: i32 = order >> 1;
    out = (i64::from(out) + ((i64::from(buf[9]) * i64::from(coef[0])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[8]) * i64::from(coef[1])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[7]) * i64::from(coef[2])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[6]) * i64::from(coef[3])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[5]) * i64::from(coef[4])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[4]) * i64::from(coef[5])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[3]) * i64::from(coef[6])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[2]) * i64::from(coef[7])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[1]) * i64::from(coef[8])) >> 16)) as i32;
    out = (i64::from(out) + ((i64::from(buf[0]) * i64::from(coef[9])) >> 16)) as i32;
    if order == 16 {
        let buf16 = &buf32[b - 16..];
        let coef16 = &coef16[10..16];
        out = (i64::from(out) + ((i64::from(buf16[5]) * i64::from(coef16[0])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf16[4]) * i64::from(coef16[1])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf16[3]) * i64::from(coef16[2])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf16[2]) * i64::from(coef16[3])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf16[1]) * i64::from(coef16[4])) >> 16)) as i32;
        out = (i64::from(out) + ((i64::from(buf16[0]) * i64::from(coef16[5])) >> 16)) as i32;
    }
    out
}

///
/// Noise shape feedback loop. `data0` is the new input value,
/// `data1` is the shift register (length `order`), `coef` has `order` entries.
/// Shifts new value into data1 while computing the weighted sum.
/// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop_c
#[inline]
pub fn nsq_noise_shape_feedback_loop_scalar(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: i32,
) -> i32 {
    let n = order as usize;
    let data1 = &mut data1[..n];
    let coef = &coef[..n];
    let mut tmp2 = data0;
    let mut tmp1 = data1[0];
    data1[0] = tmp2;
    let mut out: i32 = order >> 1;
    out = (i64::from(out) + ((i64::from(tmp2) * i64::from(coef[0])) >> 16)) as i32;
    let mut j = 2usize;
    while j < n {
        tmp2 = data1[j - 1];
        data1[j - 1] = tmp1;
        out = (i64::from(out) + ((i64::from(tmp1) * i64::from(coef[j - 1])) >> 16)) as i32;
        tmp1 = data1[j];
        data1[j] = tmp2;
        out = (i64::from(out) + ((i64::from(tmp2) * i64::from(coef[j])) >> 16)) as i32;
        j += 2;
    }
    data1[n - 1] = tmp1;
    out = (i64::from(out) + ((i64::from(tmp1) * i64::from(coef[n - 1])) >> 16)) as i32;
    out = ((out as u32) << 1) as i32;
    out
}

/// Dispatch wrapper for short prediction — routes to SIMD when available.
///
/// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction
#[cfg(feature = "simd")]
#[inline(always)]
#[must_use]
pub fn noise_shape_quantizer_short_prediction(
    buf32: &[i32],
    coef16: &[i16],
    order: i32,
    arch: Arch,
) -> i32 {
    super::simd::noise_shape_quantizer_short_prediction(buf32, coef16, order, arch)
}

/// Dispatch wrapper for short prediction (scalar-only build).
///
/// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction
#[cfg(not(feature = "simd"))]
#[inline]
#[must_use]
pub fn noise_shape_quantizer_short_prediction(
    buf32: &[i32],
    coef16: &[i16],
    order: i32,
    _arch: Arch,
) -> i32 {
    noise_shape_quantizer_short_prediction_scalar(buf32, coef16, order)
}

/// Dispatch wrapper for noise shape feedback loop — routes to SIMD when available.
///
/// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop
#[cfg(feature = "simd")]
#[inline(always)]
pub fn nsq_noise_shape_feedback_loop(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: i32,
    arch: Arch,
) -> i32 {
    super::simd::nsq_noise_shape_feedback_loop(data0, data1, coef, order, arch)
}

/// Dispatch wrapper for noise shape feedback loop (scalar-only build).
///
/// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop
#[cfg(not(feature = "simd"))]
#[inline]
pub fn nsq_noise_shape_feedback_loop(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: i32,
    _arch: Arch,
) -> i32 {
    nsq_noise_shape_feedback_loop_scalar(data0, data1, coef, order)
}
