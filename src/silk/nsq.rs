//! Noise shaping quantizer.
// Upstream C: `silk/NSQ.c`

use bytemuck::Zeroable;

use crate::{
    arch::Arch,
    silk::{
        constants::{
            HARM_SHAPE_FIR_TAPS, LTP_ORDER, MAX_LPC_ORDER, MAX_SHAPE_LPC_ORDER, NSQ_LPC_BUF_LENGTH,
        },
        fixed_point::{div32_varq, inverse32_varq, rand, smlawb, smlawt, smulbb, smulwb, smulww},
        indices::{SideInfoIndices, SignalType},
        lpc::lpc_analysis_filter,
    },
};

/// The fields of `CommonEncoderState` for the noise shaping quantizer.
///
/// With a copy of them, the caller can borrow `indices`, `nsq` and `pulses`
/// mutably.
#[derive(Copy, Clone, Debug)]
pub struct NsqConfig {
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub predict_lpc_order: usize,
    pub shaping_lpc_order: usize,
    pub n_states_delayed_decision: usize,
    pub warping_q16: i32,
    pub arch: Arch,
}

// Upstream C: silk/structs.h:silk_nsq_state
#[derive(Copy, Clone, derive_more::Debug, Zeroable)]
#[repr(C)]
pub struct NsqState {
    /// Buffer for quantized output signal, after the last `ltp_mem_length` samples before it.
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
    pub lag_prev: usize,
    pub s_ltp_buf_idx: usize,
    pub s_ltp_shp_buf_idx: usize,
    pub rand_seed: i32,
    pub prev_gain_q16: i32,
    pub rewhite_flag: bool,
}

impl NsqState {
    /// Quantizes a frame to `pulses`, and shapes the spectrum of the quantization noise.
    ///
    /// `gains_q16` holds the quantization step size of each subframe. `ar_q13`
    /// holds the noise shaping coefficients, [`MAX_SHAPE_LPC_ORDER`] per
    /// subframe, and `harm_shape_gain_q14` the long-term shaping coefficients.
    /// `lambda_q10` is the rate/distortion tradeoff.
    // Upstream C: silk/NSQ.c:silk_NSQ_c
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
        pitch_l: &[usize],
        lambda_q10: i32,
        ltp_scale_q14: i32,
    ) {
        let mut lag: usize;
        let mut start_idx: usize;
        let mut harm_shape_fir_packed_q14: i32;

        self.rand_seed = i32::from(ps_indices.seed);
        lag = self.lag_prev;
        let offset_q10 = ps_indices.quant_offset_q10();

        let lsf_interpolation_flag: usize = if i32::from(ps_indices.nlsf_interp_coef_q2) == 4 {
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

        self.s_ltp_shp_buf_idx = ltp_mem_len;
        self.s_ltp_buf_idx = ltp_mem_len;
        let mut pxq_off: usize = ltp_mem_len;
        let mut x16_off: usize = 0;
        let mut pulses_off: usize = 0;

        #[cfg(feature = "simd")]
        let use_simd = super::simd::use_nsq_sse4_1(ps_enc_c.arch);
        #[cfg(not(feature = "simd"))]
        let use_simd = false;

        for k in 0..ps_enc_c.nb_subfr {
            let a_q12_off = ((k >> 1) | (1 - lsf_interpolation_flag)) * MAX_LPC_ORDER;
            let a_q12 = &pred_coef_q12[a_q12_off..a_q12_off + ps_enc_c.predict_lpc_order];
            let b_q14_off = k * LTP_ORDER;
            let b_q14 = &ltp_coef_q14[b_q14_off..b_q14_off + LTP_ORDER];
            let ar_shp_off = k * MAX_SHAPE_LPC_ORDER;
            let ar_shp_q13 = &ar_q13[ar_shp_off..ar_shp_off + ps_enc_c.shaping_lpc_order];

            harm_shape_fir_packed_q14 = harm_shape_gain_q14[k] >> 2;
            harm_shape_fir_packed_q14 |= (harm_shape_gain_q14[k] >> 1) << 16;

            self.rewhite_flag = false;
            if ps_indices.signal_type == SignalType::Voiced {
                lag = pitch_l[k];
                if k & (3 - (lsf_interpolation_flag << 1)) == 0 {
                    start_idx = ltp_mem_len - lag - ps_enc_c.predict_lpc_order - LTP_ORDER / 2;
                    debug_assert!(start_idx > 0);
                    lpc_analysis_filter(
                        &mut s_ltp[start_idx..ltp_mem_len],
                        &self.xq[(start_idx + k * subfr_len)..][..(ltp_mem_len - start_idx)],
                        a_q12,
                    );
                    self.rewhite_flag = true;
                    self.s_ltp_buf_idx = ltp_mem_len;
                }
            }
            if use_simd {
                #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
                super::simd::nsq_scale_states_sse4_1(
                    ps_enc_c,
                    self,
                    &x16[x16_off..x16_off + subfr_len],
                    &mut x_sc_q10,
                    &s_ltp,
                    &mut s_ltp_q15,
                    k,
                    ltp_scale_q14,
                    gains_q16,
                    pitch_l,
                    ps_indices.signal_type,
                );
            } else {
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
                    ps_indices.signal_type,
                );
            }
            self.quantize_subframe(
                ps_indices.signal_type,
                &x_sc_q10,
                &mut pulses[pulses_off..pulses_off + subfr_len],
                pxq_off,
                &mut s_ltp_q15,
                a_q12,
                b_q14,
                ar_shp_q13,
                lag,
                harm_shape_fir_packed_q14,
                tilt_q14[k],
                lf_shp_q14[k],
                gains_q16[k],
                lambda_q10,
                offset_q10,
                subfr_len,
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

    /// Quantizes a subframe, and writes the output to `self.xq` from `xq_off` on.
    // Upstream C: silk/NSQ.c:silk_noise_shape_quantizer
    #[inline]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn quantize_subframe(
        &mut self,
        signal_type: SignalType,
        x_sc_q10: &[i32],
        pulses: &mut [i8],
        xq_off: usize,
        s_ltp_q15: &mut [i32],
        a_q12: &[i16],
        b_q14: &[i16],
        ar_shp_q13: &[i16],
        lag: usize,
        harm_shape_fir_packed_q14: i32,
        tilt_q14: i32,
        lf_shp_q14: i32,
        gain_q16: i32,
        lambda_q10: i32,
        offset_q10: i32,
        length: usize,
        shaping_lpc_order: usize,
        predict_lpc_order: usize,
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

        // The taps of both long-term filters are centered `lag` samples back.
        let mut shp_lag_idx = self.s_ltp_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2;

        let pred_lag_base = self.s_ltp_buf_idx - lag - LTP_ORDER / 2;

        // This is the position of the newest sample in `s_lpc_q14`.
        let mut lpc_idx: usize = NSQ_LPC_BUF_LENGTH - 1;

        // Pre-slice to hoist bounds checks out of the hot loop.
        let x_sc_q10 = &x_sc_q10[..length];
        let pulses = &mut pulses[..length];
        let coefs = PredictionCoefs::new(a_q12);

        for _i in 0..length {
            self.rand_seed = rand(self.rand_seed);

            // LPC prediction: pass slice ending at current position
            lpc_pred_q10 = noise_shape_quantizer_short_prediction(
                &self.s_lpc_q14[..lpc_idx + 1],
                &coefs,
                predict_lpc_order,
                _arch,
            );

            // LTP prediction
            if signal_type == SignalType::Voiced {
                let window = &s_ltp_q15[pred_lag_base + _i..][..LTP_ORDER];
                // This offsets the bias of five `smlawb` calls, because each one rounds down.
                ltp_pred_q13 = 2;
                ltp_pred_q13 = smlawb(ltp_pred_q13, window[4], i32::from(b_q14[0]));
                ltp_pred_q13 = smlawb(ltp_pred_q13, window[3], i32::from(b_q14[1]));
                ltp_pred_q13 = smlawb(ltp_pred_q13, window[2], i32::from(b_q14[2]));
                ltp_pred_q13 = smlawb(ltp_pred_q13, window[1], i32::from(b_q14[3]));
                ltp_pred_q13 = smlawb(ltp_pred_q13, window[0], i32::from(b_q14[4]));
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

            n_ar_q12 = smlawb(n_ar_q12, self.s_lf_ar_shp_q14, tilt_q14);

            n_lf_q12 = smulwb(self.s_ltp_shp_q14[self.s_ltp_shp_buf_idx - 1], lf_shp_q14);
            n_lf_q12 = smlawt(n_lf_q12, self.s_lf_ar_shp_q14, lf_shp_q14);

            debug_assert!(lag > 0 || signal_type != SignalType::Voiced);

            // `tmp1` is in Q12, or in Q13 with the long-term terms. The rounding shift gives Q10.
            tmp1 = (lpc_pred_q10 << 2).wrapping_sub(n_ar_q12);
            tmp1 = tmp1.wrapping_sub(n_lf_q12);
            if lag > 0 {
                n_ltp_q13 = smulwb(
                    self.s_ltp_shp_q14[shp_lag_idx]
                        .saturating_add(self.s_ltp_shp_q14[shp_lag_idx - 2]),
                    harm_shape_fir_packed_q14,
                );
                n_ltp_q13 = smlawt(
                    n_ltp_q13,
                    self.s_ltp_shp_q14[shp_lag_idx - 1],
                    harm_shape_fir_packed_q14,
                );
                n_ltp_q13 <<= 1; // Q12 -> Q13
                shp_lag_idx += 1;
                tmp2 = ltp_pred_q13 - n_ltp_q13;
                tmp1 = tmp2.wrapping_add(tmp1 << 1);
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
                // The rate moves the best level towards zero by half of lambda. This is more than a
                // pulse here, so without the offset the two candidates below could miss it.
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
                q1_q10 = (q1_q0 << 10) - 80;
                q1_q10 += offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q20 = smulbb(q1_q10, lambda_q10);
                rd2_q20 = smulbb(q2_q10, lambda_q10);
            } else if q1_q0 == 0 {
                q1_q10 = offset_q10;
                q2_q10 = q1_q10 + (1024 - 80);
                rd1_q20 = smulbb(q1_q10, lambda_q10);
                rd2_q20 = smulbb(q2_q10, lambda_q10);
            } else if q1_q0 == -1 {
                q2_q10 = offset_q10;
                q1_q10 = q2_q10 - (1024 - 80);
                rd1_q20 = smulbb(-q1_q10, lambda_q10);
                rd2_q20 = smulbb(q2_q10, lambda_q10);
            } else {
                q1_q10 = (q1_q0 << 10) + 80;
                q1_q10 += offset_q10;
                q2_q10 = q1_q10 + 1024;
                rd1_q20 = smulbb(-q1_q10, lambda_q10);
                rd2_q20 = smulbb(-q2_q10, lambda_q10);
            }
            rr_q10 = r_q10 - q1_q10;
            rd1_q20 += smulbb(rr_q10, rr_q10);
            rr_q10 = r_q10 - q2_q10;
            rd2_q20 += smulbb(rr_q10, rr_q10);
            if rd2_q20 < rd1_q20 {
                q1_q10 = q2_q10;
            }

            pulses[_i] = (if 10 == 1 {
                (q1_q10 >> 1) + (q1_q10 & 1)
            } else {
                ((q1_q10 >> (10 - 1)) + 1) >> 1
            }) as i8;

            // Excitation
            exc_q14 = q1_q10 << 4;
            if self.rand_seed < 0 {
                exc_q14 = -exc_q14;
            }
            lpc_exc_q14 = exc_q14 + (ltp_pred_q13 << 1);
            xq_q14 = lpc_exc_q14.wrapping_add(lpc_pred_q10 << 4);

            self.xq[xq_off + _i] = (if (if 8 == 1 {
                (smulww(xq_q14, gain_q10) >> 1) + (smulww(xq_q14, gain_q10) & 1)
            } else {
                ((smulww(xq_q14, gain_q10) >> (8 - 1)) + 1) >> 1
            }) > i32::from(i16::MAX)
            {
                i32::from(i16::MAX)
            } else if (if 8 == 1 {
                (smulww(xq_q14, gain_q10) >> 1) + (smulww(xq_q14, gain_q10) & 1)
            } else {
                ((smulww(xq_q14, gain_q10) >> (8 - 1)) + 1) >> 1
            }) < i32::from(i16::MIN)
            {
                i32::from(i16::MIN)
            } else if 8 == 1 {
                (smulww(xq_q14, gain_q10) >> 1) + (smulww(xq_q14, gain_q10) & 1)
            } else {
                ((smulww(xq_q14, gain_q10) >> (8 - 1)) + 1) >> 1
            }) as i16;

            // Update state
            lpc_idx += 1;
            self.s_lpc_q14[lpc_idx] = xq_q14;

            self.s_diff_shp_q14 = xq_q14.wrapping_sub(x_sc_q10[_i] << 4);
            s_lf_ar_shp_q14 = self.s_diff_shp_q14.wrapping_sub(n_ar_q12 << 2);
            self.s_lf_ar_shp_q14 = s_lf_ar_shp_q14;

            self.s_ltp_shp_q14[self.s_ltp_shp_buf_idx] =
                s_lf_ar_shp_q14.wrapping_sub(n_lf_q12 << 2);
            s_ltp_q15[self.s_ltp_buf_idx] = lpc_exc_q14 << 1;
            self.s_ltp_shp_buf_idx += 1;
            self.s_ltp_buf_idx += 1;

            self.rand_seed = self.rand_seed.wrapping_add(i32::from(pulses[_i]));
        }

        // Copy last NSQ_LPC_BUF_LENGTH values to the beginning
        self.s_lpc_q14
            .copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
    }

    /// Scales the input with 1 / gain, and adapts the states to a changed gain.
    ///
    /// After a rewhitening, `s_ltp` holds the re-whitened LTP state in Q0, and
    /// `s_ltp_q15` receives the LTP state matching the scaled input.
    // Upstream C: silk/NSQ.c:silk_nsq_scale_states
    #[inline]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    fn scale_states(
        &mut self,
        ps_enc_c: &NsqConfig,
        x16: &[i16],
        x_sc_q10: &mut [i32],
        s_ltp: &[i16],
        s_ltp_q15: &mut [i32],
        subfr: usize,
        ltp_scale_q14: i32,
        gains_q16: &[i32],
        pitch_l: &[usize],
        signal_type: SignalType,
    ) {
        let lag = pitch_l[subfr];
        let mut inv_gain_q31 = inverse32_varq(
            if gains_q16[subfr] > 1 {
                gains_q16[subfr]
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
            x_sc_q10[_i] = smulww(i32::from(x16[_i]), inv_gain_q26);
        }

        if self.rewhite_flag {
            if subfr == 0 {
                inv_gain_q31 = smulwb(inv_gain_q31, ltp_scale_q14) << 2;
            }
            let start = self.s_ltp_buf_idx - lag - LTP_ORDER / 2;
            let end = self.s_ltp_buf_idx;
            for _i in start..end {
                s_ltp_q15[_i] = smulwb(inv_gain_q31, i32::from(s_ltp[_i]));
            }
        }

        if gains_q16[subfr] != self.prev_gain_q16 {
            let gain_adj_q16 = div32_varq(self.prev_gain_q16, gains_q16[subfr], 16);

            let shp_start = self.s_ltp_shp_buf_idx - ps_enc_c.ltp_mem_length;
            let shp_end = self.s_ltp_shp_buf_idx;
            for _i in shp_start..shp_end {
                self.s_ltp_shp_q14[_i] = smulww(gain_adj_q16, self.s_ltp_shp_q14[_i]);
            }

            if signal_type == SignalType::Voiced && !self.rewhite_flag {
                let start = self.s_ltp_buf_idx - lag - LTP_ORDER / 2;
                let end = self.s_ltp_buf_idx;
                for val in s_ltp_q15[start..end].iter_mut() {
                    *val = smulww(gain_adj_q16, *val);
                }
            }

            self.s_lf_ar_shp_q14 = smulww(gain_adj_q16, self.s_lf_ar_shp_q14);
            self.s_diff_shp_q14 = smulww(gain_adj_q16, self.s_diff_shp_q14);

            for _i in 0..NSQ_LPC_BUF_LENGTH {
                self.s_lpc_q14[_i] = smulww(gain_adj_q16, self.s_lpc_q14[_i]);
            }
            for _i in 0..MAX_SHAPE_LPC_ORDER {
                self.s_ar2_q14[_i] = smulww(gain_adj_q16, self.s_ar2_q14[_i]);
            }

            self.prev_gain_q16 = gains_q16[subfr];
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
            rewhite_flag: false,
        }
    }
}

/// Short-term prediction coefficients of a subframe.
#[derive(Copy, Clone, Debug)]
pub struct PredictionCoefs<'a> {
    pub(crate) a_q12: &'a [i16],
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            all(target_arch = "arm", target_feature = "v7", feature = "nightly")
        )
    ))]
    pub(crate) reversed_q27: [i32; MAX_LPC_ORDER],
}

impl<'a> PredictionCoefs<'a> {
    /// Prepares the coefficients for the prediction code of the CPU.
    ///
    /// For the vectorized calculation with NEON, this reverses the
    /// coefficients, converts them to 32 bits, and shifts them for
    /// `vqdmulhq_s32`.
    // Upstream C: silk/arm/NSQ_neon.h:silk_short_prediction_create_arch_coef
    #[inline]
    #[must_use]
    pub fn new(a_q12: &'a [i16]) -> Self {
        Self {
            a_q12,
            #[cfg(all(
                feature = "simd",
                any(
                    target_arch = "aarch64",
                    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
                )
            ))]
            reversed_q27: super::simd::neon::reverse_prediction_coefs(a_q12),
        }
    }
}

/// Predicts a sample from the last `order` values of `buf32`, the newest one last.
///
/// `order` is 10 or 16. States in Q14 and coefficients in Q12 give Q10.
// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction_c
#[inline(always)]
#[must_use]
pub fn noise_shape_quantizer_short_prediction_scalar(
    buf32: &[i32],
    coef16: &[i16],
    order: usize,
) -> i32 {
    // Pre-slice to the last 10 elements to hoist bounds checks.
    let b = buf32.len();
    let buf = &buf32[b - 10..];
    let coef = &coef16[..10];
    // This offsets the bias of `order` calls of `smlawb`, because each one rounds down.
    let mut out: i32 = order as i32 >> 1;
    out = smlawb(out, buf[9], i32::from(coef[0]));
    out = smlawb(out, buf[8], i32::from(coef[1]));
    out = smlawb(out, buf[7], i32::from(coef[2]));
    out = smlawb(out, buf[6], i32::from(coef[3]));
    out = smlawb(out, buf[5], i32::from(coef[4]));
    out = smlawb(out, buf[4], i32::from(coef[5]));
    out = smlawb(out, buf[3], i32::from(coef[6]));
    out = smlawb(out, buf[2], i32::from(coef[7]));
    out = smlawb(out, buf[1], i32::from(coef[8]));
    out = smlawb(out, buf[0], i32::from(coef[9]));
    if order == 16 {
        let buf16 = &buf32[b - 16..];
        let coef16 = &coef16[10..16];
        out = smlawb(out, buf16[5], i32::from(coef16[0]));
        out = smlawb(out, buf16[4], i32::from(coef16[1]));
        out = smlawb(out, buf16[3], i32::from(coef16[2]));
        out = smlawb(out, buf16[2], i32::from(coef16[3]));
        out = smlawb(out, buf16[1], i32::from(coef16[4]));
        out = smlawb(out, buf16[0], i32::from(coef16[5]));
    }
    out
}

/// Shifts `data0` into the front of `data1`, and returns the sum weighted with `coef`.
///
/// `order` is even. States in Q14 and coefficients in Q13 give Q12.
// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop_c
#[inline]
pub fn nsq_noise_shape_feedback_loop_scalar(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: usize,
) -> i32 {
    let n = order;
    let data1 = &mut data1[..n];
    let coef = &coef[..n];
    let mut tmp2 = data0;
    let mut tmp1 = data1[0];
    data1[0] = tmp2;
    let mut out: i32 = order as i32 >> 1;
    out = smlawb(out, tmp2, i32::from(coef[0]));
    let mut j = 2usize;
    while j < n {
        tmp2 = data1[j - 1];
        data1[j - 1] = tmp1;
        out = smlawb(out, tmp1, i32::from(coef[j - 1]));
        tmp1 = data1[j];
        data1[j] = tmp2;
        out = smlawb(out, tmp2, i32::from(coef[j]));
        j += 2;
    }
    data1[n - 1] = tmp1;
    out = smlawb(out, tmp1, i32::from(coef[n - 1]));
    out <<= 1; // Q11 -> Q12
    out
}

/// Dispatches [`noise_shape_quantizer_short_prediction_scalar`] to the best kernel for `arch`.
///
/// `buf32` must hold [`MAX_LPC_ORDER`] values at every order.
// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction
#[cfg(feature = "simd")]
#[inline(always)]
#[must_use]
pub fn noise_shape_quantizer_short_prediction(
    buf32: &[i32],
    coefs: &PredictionCoefs<'_>,
    order: usize,
    arch: Arch,
) -> i32 {
    super::simd::noise_shape_quantizer_short_prediction(buf32, coefs, order, arch)
}

/// Calls [`noise_shape_quantizer_short_prediction_scalar`], in a build without SIMD.
// Upstream C: silk/NSQ.h:silk_noise_shape_quantizer_short_prediction
#[cfg(not(feature = "simd"))]
#[inline]
#[must_use]
pub fn noise_shape_quantizer_short_prediction(
    buf32: &[i32],
    coefs: &PredictionCoefs<'_>,
    order: usize,
    _arch: Arch,
) -> i32 {
    noise_shape_quantizer_short_prediction_scalar(buf32, coefs.a_q12, order)
}

/// Dispatches [`nsq_noise_shape_feedback_loop_scalar`] to the best kernel for `arch`.
// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop
#[cfg(feature = "simd")]
#[inline(always)]
pub fn nsq_noise_shape_feedback_loop(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: usize,
    arch: Arch,
) -> i32 {
    super::simd::nsq_noise_shape_feedback_loop(data0, data1, coef, order, arch)
}

/// Calls [`nsq_noise_shape_feedback_loop_scalar`], in a build without SIMD.
// Upstream C: silk/NSQ.h:silk_NSQ_noise_shape_feedback_loop
#[cfg(not(feature = "simd"))]
#[inline]
pub fn nsq_noise_shape_feedback_loop(
    data0: i32,
    data1: &mut [i32],
    coef: &[i16],
    order: usize,
    _arch: Arch,
) -> i32 {
    nsq_noise_shape_feedback_loop_scalar(data0, data1, coef, order)
}

#[cfg(all(
    test,
    feature = "simd",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod tests {
    use core::array;

    use super::*;
    use crate::{arch::select_arch, silk::simd::nsq_scale_states_sse4_1};

    fn assert_same_scaling(scalar: &NsqState, sse4_1: &NsqState, case: usize) {
        assert_eq!(scalar.s_ltp_shp_q14, sse4_1.s_ltp_shp_q14, "case {case}");
        assert_eq!(scalar.s_lpc_q14, sse4_1.s_lpc_q14, "case {case}");
        assert_eq!(scalar.s_ar2_q14, sse4_1.s_ar2_q14, "case {case}");
        let single = |s: &NsqState| (s.s_lf_ar_shp_q14, s.s_diff_shp_q14, s.prev_gain_q16);
        assert_eq!(single(scalar), single(sse4_1), "case {case}");
    }

    #[test]
    fn sse4_1_scale_states_matches_the_scalar_code() {
        let arch = select_arch();
        if !arch.has_sse4_1() {
            return;
        }
        let mut seed = 1;
        let mut next = || {
            seed = rand(seed);
            seed
        };
        for case in 0..1000 {
            let config = NsqConfig {
                nb_subfr: 4,
                frame_length: 320,
                subfr_length: [40, 60, 78, 80][case / 4 % 4],
                ltp_mem_length: 320 - case % 6,
                predict_lpc_order: 16,
                shaping_lpc_order: 16,
                n_states_delayed_decision: 1,
                warping_q16: 0,
                arch,
            };
            let subfr = case % 4;
            let signal_type = [SignalType::Unvoiced, SignalType::Voiced][case / 5 % 2];
            let pitch_l: [usize; 4] = array::from_fn(|_| 16 + next().unsigned_abs() as usize % 272);
            let gains_q16: [i32; 4] = array::from_fn(|_| 81_920 + (next() >> 1).abs());
            let mut scalar = NsqState {
                s_ltp_shp_q14: array::from_fn(|_| next()),
                s_lpc_q14: array::from_fn(|_| next()),
                s_ar2_q14: array::from_fn(|_| next()),
                s_lf_ar_shp_q14: next(),
                s_diff_shp_q14: next(),
                s_ltp_buf_idx: 320,
                s_ltp_shp_buf_idx: 320,
                prev_gain_q16: gains_q16[case % 7 % 4],
                rewhite_flag: case % 3 == 0,
                ..Default::default()
            };
            let mut sse4_1 = scalar;
            let x16: [i16; 80] = array::from_fn(|_| (next() >> 16) as i16);
            let s_ltp: [i16; 640] = array::from_fn(|_| (next() >> 16) as i16);
            let mut scalar_x = [0; 80];
            let mut sse4_1_x = [0; 80];
            let mut scalar_ltp: [i32; 640] = array::from_fn(|_| next());
            let mut sse4_1_ltp = scalar_ltp;

            scalar.scale_states(
                &config,
                &x16,
                &mut scalar_x,
                &s_ltp,
                &mut scalar_ltp,
                subfr,
                15_565,
                &gains_q16,
                &pitch_l,
                signal_type,
            );
            nsq_scale_states_sse4_1(
                &config,
                &mut sse4_1,
                &x16,
                &mut sse4_1_x,
                &s_ltp,
                &mut sse4_1_ltp,
                subfr,
                15_565,
                &gains_q16,
                &pitch_l,
                signal_type,
            );

            assert_eq!(scalar_x, sse4_1_x, "case {case}");
            assert_eq!(scalar_ltp, sse4_1_ltp, "case {case}");
            assert_same_scaling(&scalar, &sse4_1, case);
        }
    }
}
