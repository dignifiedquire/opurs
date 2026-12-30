//! Packet loss concealment.
// Upstream C: `silk/PLC.c`

use core::cmp;

use bytemuck::Zeroable;

#[cfg(feature = "deep-plc")]
use crate::celt::float_cast::double_to_int;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
#[cfg(feature = "deep-plc")]
use crate::float;
#[cfg(not(feature = "simd"))]
use crate::silk::lpc::lpc_inverse_pred_gain_scalar;
#[cfg(feature = "simd")]
use crate::silk::simd::lpc_inverse_pred_gain;
use crate::{
    arch::Arch,
    silk::{
        constants::{LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_SUB_FRAME_LENGTH},
        decoder_state::{DecoderFrameParams, DecoderState},
        energy::{ShiftedEnergy, sum_sqr_shift},
        fixed_point::{
            clz32, fix_const, inverse32_varq, lshift_sat32, rand, rshift_round, sat16, smlawb,
            smulbb, smulwb, smulww, sqrt_approx,
        },
        indices::SignalType,
        lpc::{bwexpander, lpc_analysis_filter},
    },
};

// const BWE_COEF: f64 = 0.99;

/// 0.7 in Q14.
const V_PITCH_GAIN_START_MIN_Q14: i32 = 11469;

/// 0.95 in Q14.
const V_PITCH_GAIN_START_MAX_Q14: i32 = 15565;
const RAND_BUF_MASK: i32 = RAND_BUF_SIZE as i32 - 1;
const RAND_BUF_SIZE: usize = 128;
const NB_ATT: usize = 2;
/// 0.99 in the first lost frame, 0.95 in later ones.
const HARM_ATT_Q15: [i16; 2] = [32440, 31130];
/// 0.95 in the first lost frame, 0.8 in later ones.
const PLC_RAND_ATTENUATE_V_Q15: [i16; 2] = [31130, 26214];
/// 0.99 in the first lost frame, 0.9 in later ones.
const PLC_RAND_ATTENUATE_UV_Q15: [i16; 2] = [32440, 29491];

/// Whether a frame arrived.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Reception {
    Received,
    Lost,
}

/// State of the packet loss concealment, with the parameters of earlier frames.
// Upstream C: silk/structs.h:silk_PLC_struct
#[derive(Copy, Clone, derive_more::Debug, Zeroable)]
#[repr(C)]
pub struct ConcealmentState {
    /// Pitch lag to use for voiced concealment.
    pub pitch_l_q8: i32,
    /// LTP coefficients to use for voiced concealment.
    #[debug(skip)]
    pub ltp_coef_q14: [i16; LTP_ORDER],
    #[debug(skip)]
    pub prev_lpc_q12: [i16; MAX_LPC_ORDER],
    /// Whether the previous frame was lost.
    pub last_frame_lost: bool,
    /// Seed for unvoiced signal generation.
    pub rand_seed: i32,
    /// Scaling of the unvoiced random signal.
    pub rand_scale_q14: i16,
    pub conc_energy: i32,
    pub conc_energy_shift: i32,
    pub prev_ltp_scale_q14: i16,
    pub prev_gain_q16: [i32; 2],
    pub fs_khz: usize,
    pub nb_subfr: usize,
    pub subfr_length: usize,
    /// Whether Deep PLC is enabled, at complexity 5 and above.
    pub enable_deep_plc: bool,
    /// The last samples of the last received frame, as OSCE left them.
    #[cfg(feature = "osce")]
    #[debug(skip)]
    pub prev_osce_out: [i16; MAX_LPC_ORDER],
}

impl DecoderState {
    // Upstream C: silk/PLC.c:silk_PLC_Reset
    pub(crate) fn reset_concealment(&mut self) {
        self.plc.pitch_l_q8 = (self.frame_length as i32) << (8 - 1);
        self.plc.prev_gain_q16[0] = fix_const!(1.0, 16);
        self.plc.prev_gain_q16[1] = fix_const!(1.0, 16);
        self.plc.subfr_length = 20;
        self.plc.nb_subfr = 2;
    }

    // Upstream C: silk/PLC.c:silk_PLC
    #[inline]
    pub(crate) fn conceal_or_update(
        &mut self,
        ps_dec_ctrl: &mut DecoderFrameParams,
        frame: &mut [i16],
        reception: Reception,
        #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
        arch: Arch,
    ) {
        if self.fs_khz != self.plc.fs_khz {
            self.reset_concealment();
            self.plc.fs_khz = self.fs_khz;
        }
        if reception == Reception::Lost {
            self.conceal(
                ps_dec_ctrl,
                frame,
                #[cfg(feature = "deep-plc")]
                lpcnet,
                arch,
            );
            self.loss_cnt += 1;
        } else {
            self.update_concealment(ps_dec_ctrl);
            #[cfg(feature = "deep-plc")]
            {
                if let Some(lpcnet) = lpcnet
                    && self.plc.fs_khz == 16
                {
                    let subfr_length = self.subfr_length;
                    for k in (0..self.nb_subfr).step_by(2) {
                        lpcnet.update(&frame[k * subfr_length..(k + 2) * subfr_length]);
                    }
                }
            }
        };
    }

    /// Updates the state of PLC with the pitch, filters and gains of a received frame.
    // Upstream C: silk/PLC.c:silk_PLC_update
    #[inline]
    fn update_concealment(&mut self, ps_dec_ctrl: &mut DecoderFrameParams) {
        let ps_plc = &mut self.plc;

        /* Update parameters used in case of packet loss */
        self.prev_signal_type = self.indices.signal_type;
        let mut ltp_gain_q14 = 0;
        if self.indices.signal_type == SignalType::Voiced {
            /* Find the parameters for the last subframe which contains a pitch pulse */
            for j in 0..cmp::min(
                ps_dec_ctrl.pitch_l[self.nb_subfr - 1].div_ceil(self.subfr_length),
                self.nb_subfr,
            ) {
                let mut temp_ltp_gain_q14 = 0;
                for _i in 0..LTP_ORDER {
                    temp_ltp_gain_q14 += i32::from(
                        ps_dec_ctrl.ltp_coef_q14[(self.nb_subfr - 1 - j) * LTP_ORDER + _i],
                    );
                }
                if temp_ltp_gain_q14 > ltp_gain_q14 {
                    ltp_gain_q14 = temp_ltp_gain_q14;
                    ps_plc.ltp_coef_q14.copy_from_slice(
                        &ps_dec_ctrl.ltp_coef_q14[(self.nb_subfr - 1 - j) * LTP_ORDER..]
                            [..LTP_ORDER],
                    );
                    ps_plc.pitch_l_q8 = (ps_dec_ctrl.pitch_l[self.nb_subfr - 1 - j] as i32) << 8;
                }
            }

            ps_plc.ltp_coef_q14.fill(0);
            ps_plc.ltp_coef_q14[LTP_ORDER / 2] = ltp_gain_q14 as i16;

            /* Limit LT coefs */
            if ltp_gain_q14 < V_PITCH_GAIN_START_MIN_Q14 {
                let tmp = V_PITCH_GAIN_START_MIN_Q14 << 10;
                let scale_q10 = tmp / cmp::max(ltp_gain_q14, 1);
                for _i in 0..LTP_ORDER {
                    ps_plc.ltp_coef_q14[_i] =
                        (smulbb(i32::from(ps_plc.ltp_coef_q14[_i]), scale_q10) >> 10) as i16;
                }
            } else if ltp_gain_q14 > V_PITCH_GAIN_START_MAX_Q14 {
                let tmp_0 = V_PITCH_GAIN_START_MAX_Q14 << 14;
                let scale_q14 = tmp_0 / cmp::max(ltp_gain_q14, 1);
                for _i in 0..LTP_ORDER {
                    ps_plc.ltp_coef_q14[_i] =
                        (smulbb(i32::from(ps_plc.ltp_coef_q14[_i]), scale_q14) >> 14) as i16;
                }
            }
        } else {
            ps_plc.pitch_l_q8 = (18 * self.fs_khz as i32) << 8;
            ps_plc.ltp_coef_q14.fill(0);
        }

        /* Save LPC coefficients */
        ps_plc.prev_lpc_q12[..self.lpc_order]
            .copy_from_slice(&ps_dec_ctrl.pred_coef_q12[1][..self.lpc_order]);
        ps_plc.prev_ltp_scale_q14 = ps_dec_ctrl.ltp_scale_q14 as i16;

        /* Save last two gains */
        ps_plc
            .prev_gain_q16
            .copy_from_slice(&ps_dec_ctrl.gains_q16[self.nb_subfr - 2..][..2]);

        ps_plc.subfr_length = self.subfr_length;
        ps_plc.nb_subfr = self.nb_subfr;
    }

    // Upstream C: silk/PLC.c:silk_PLC_conceal
    #[inline]
    fn conceal(
        &mut self,
        ps_dec_ctrl: &mut DecoderFrameParams,
        frame: &mut [i16],
        #[cfg(feature = "deep-plc")] lpcnet: Option<&mut PlcState>,
        _arch: Arch,
    ) {
        // Max: ltp_mem_length(320) + frame_length(320) = 640
        let mut s_ltp_q14 = [0i32; 2 * MAX_FRAME_LENGTH];
        let mut s_ltp = [0i16; MAX_FRAME_LENGTH];

        let prev_gain_q10: [i32; 2] = [
            self.plc.prev_gain_q16[0] >> 6,
            self.plc.prev_gain_q16[1] >> 6,
        ];

        if self.first_frame_after_reset {
            self.plc.prev_lpc_q12.fill(0);
        }

        let [first, second] = plc_energy(
            &self.exc_q14,
            &prev_gain_q10,
            self.subfr_length,
            self.nb_subfr,
        );

        let ps_plc = &self.plc;
        let rand_off = if first.energy >> second.shift < second.energy >> first.shift {
            /* First sub-frame has lowest energy */
            ((ps_plc.nb_subfr - 1) * ps_plc.subfr_length).saturating_sub(RAND_BUF_SIZE)
        } else {
            /* Second sub-frame has lowest energy */
            (ps_plc.nb_subfr * ps_plc.subfr_length).saturating_sub(RAND_BUF_SIZE)
        };

        /* Set up Gain to random noise component */
        let mut b_q14: [i16; LTP_ORDER] = self.plc.ltp_coef_q14;
        let mut rand_scale_q14: i16 = self.plc.rand_scale_q14;

        /* Set up attenuation gains */
        let harm_gain_q15 = i32::from(HARM_ATT_Q15[(NB_ATT - 1).min(self.loss_cnt)]);
        let mut rand_gain_q15 = if self.prev_signal_type == SignalType::Voiced {
            i32::from(PLC_RAND_ATTENUATE_V_Q15[(NB_ATT - 1).min(self.loss_cnt)])
        } else {
            i32::from(PLC_RAND_ATTENUATE_UV_Q15[(NB_ATT - 1).min(self.loss_cnt)])
        };

        /* LPC concealment. Apply BWE to previous LPC */
        bwexpander(
            &mut self.plc.prev_lpc_q12[..self.lpc_order],
            fix_const!(0.99, 16),
        );

        /* Preload LPC coefficients to array on stack */
        let mut a_q12 = [0i16; MAX_LPC_ORDER];
        a_q12[..self.lpc_order].copy_from_slice(&self.plc.prev_lpc_q12[..self.lpc_order]);

        /* First lost frame */
        if self.loss_cnt == 0 {
            rand_scale_q14 = (1 << 14) as i16;

            if self.prev_signal_type == SignalType::Voiced {
                /* Reduce random noise Gain for voiced frames */
                for b in &b_q14[..LTP_ORDER] {
                    rand_scale_q14 = (i32::from(rand_scale_q14) - i32::from(*b)) as i16;
                }
                rand_scale_q14 = rand_scale_q14.max(3277); /* 0.2 */
                rand_scale_q14 = (smulbb(
                    i32::from(rand_scale_q14),
                    i32::from(self.plc.prev_ltp_scale_q14),
                ) >> 14) as i16;
            } else {
                /* Reduce random noise for unvoiced frames with high LPC gain */
                let inv_gain_q30 = {
                    #[cfg(feature = "simd")]
                    {
                        lpc_inverse_pred_gain(&self.plc.prev_lpc_q12[..self.lpc_order], _arch)
                    }
                    #[cfg(not(feature = "simd"))]
                    {
                        lpc_inverse_pred_gain_scalar(&self.plc.prev_lpc_q12[..self.lpc_order])
                    }
                };
                let mut down_scale_q30 = ((1i32) << 30 >> 3).min(inv_gain_q30);
                down_scale_q30 = ((1i32) << 30 >> 8).max(down_scale_q30);
                down_scale_q30 <<= 3;
                rand_gain_q15 = smulwb(down_scale_q30, rand_gain_q15) >> 14;
            }
        }

        let mut rand_seed = self.plc.rand_seed;
        let mut lag = rshift_round(self.plc.pitch_l_q8, 8) as usize;
        let mut s_ltp_buf_idx = self.ltp_mem_length;

        /* Rewhiten LTP state */
        let idx = self.ltp_mem_length - lag - self.lpc_order - LTP_ORDER / 2;
        debug_assert!(idx > 0);
        lpc_analysis_filter(
            &mut s_ltp[idx..self.ltp_mem_length],
            &self.out_buf[idx..self.ltp_mem_length],
            &a_q12[..self.lpc_order],
        );

        /* Scale LTP state */
        let mut inv_gain_q30 = inverse32_varq(self.plc.prev_gain_q16[1], 46);
        inv_gain_q30 = inv_gain_q30.min(0x7fffffff >> 1);
        for _i in (idx + self.lpc_order)..self.ltp_mem_length {
            s_ltp_q14[_i] = smulwb(inv_gain_q30, i32::from(s_ltp[_i]));
        }

        /***************************/
        /* LTP synthesis filtering */
        /***************************/
        for _k in 0..self.nb_subfr {
            let pred_lag_base = s_ltp_buf_idx - lag - LTP_ORDER / 2;
            for _i in 0..self.subfr_length {
                let window = &s_ltp_q14[pred_lag_base + _i..][..LTP_ORDER];
                // The 2 offsets the rounding of the 5 products toward negative infinity.
                let mut ltp_pred_q12 = 2i32;
                ltp_pred_q12 = smlawb(ltp_pred_q12, window[4], i32::from(b_q14[0]));
                ltp_pred_q12 = smlawb(ltp_pred_q12, window[3], i32::from(b_q14[1]));
                ltp_pred_q12 = smlawb(ltp_pred_q12, window[2], i32::from(b_q14[2]));
                ltp_pred_q12 = smlawb(ltp_pred_q12, window[1], i32::from(b_q14[3]));
                ltp_pred_q12 = smlawb(ltp_pred_q12, window[0], i32::from(b_q14[4]));

                /* Generate LPC excitation */
                rand_seed = rand(rand_seed);
                let ridx = (rand_seed >> 25 & RAND_BUF_MASK) as usize;
                let rand_val = self.exc_q14[rand_off + ridx];
                s_ltp_q14[s_ltp_buf_idx + _i] =
                    smlawb(ltp_pred_q12, rand_val, i32::from(rand_scale_q14)) << 2;
            }
            s_ltp_buf_idx += self.subfr_length;

            /* Gradually reduce LTP gain */
            for b in b_q14[..LTP_ORDER].iter_mut() {
                *b = ((i32::from(harm_gain_q15 as i16) * i32::from(*b)) >> 15) as i16;
            }
            /* Gradually reduce excitation gain */
            rand_scale_q14 =
                ((i32::from(rand_scale_q14) * i32::from(rand_gain_q15 as i16)) >> 15) as i16;

            /* Slowly increase pitch lag */
            self.plc.pitch_l_q8 = smlawb(self.plc.pitch_l_q8, self.plc.pitch_l_q8, 655);
            self.plc.pitch_l_q8 = self.plc.pitch_l_q8.min((18 * self.fs_khz as i32) << 8);
            lag = rshift_round(self.plc.pitch_l_q8, 8) as usize;
        }

        /***************************/
        /* LPC synthesis filtering */
        /***************************/
        let s_lpc_off = self.ltp_mem_length - MAX_LPC_ORDER;

        // The state holds the frame before OSCE, so this adds what OSCE changed.
        #[cfg(feature = "osce")]
        if self.loss_cnt == 0 {
            let decoded = &self.out_buf[s_lpc_off..self.ltp_mem_length];
            for ((state, &enhanced), &decoded) in self
                .s_lpc_q14_buf
                .iter_mut()
                .zip(&self.plc.prev_osce_out)
                .zip(decoded)
            {
                let change = i32::from(enhanced) - i32::from(decoded);
                *state = state.saturating_add(smulww(inv_gain_q30, change));
            }
        }

        /* Copy LPC state */
        s_ltp_q14[s_lpc_off..s_lpc_off + MAX_LPC_ORDER]
            .copy_from_slice(&self.s_lpc_q14_buf[..MAX_LPC_ORDER]);

        debug_assert!(self.lpc_order >= 10); /* check that unrolling works */
        for (_i, frame_i) in frame.iter_mut().take(self.frame_length).enumerate() {
            let window = &mut s_ltp_q14[s_lpc_off + _i..][..=MAX_LPC_ORDER];
            // Half the order offsets the rounding of the products toward negative infinity.
            let mut lpc_pred_q10 = (self.lpc_order as i32) >> 1;
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[15], i32::from(a_q12[0]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[14], i32::from(a_q12[1]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[13], i32::from(a_q12[2]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[12], i32::from(a_q12[3]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[11], i32::from(a_q12[4]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[10], i32::from(a_q12[5]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[9], i32::from(a_q12[6]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[8], i32::from(a_q12[7]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[7], i32::from(a_q12[8]));
            lpc_pred_q10 = smlawb(lpc_pred_q10, window[6], i32::from(a_q12[9]));
            for j in 10..self.lpc_order {
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    window[MAX_LPC_ORDER - 1 - j],
                    i32::from(a_q12[j]),
                );
            }

            /* Add prediction to LPC excitation: silk_ADD_SAT32(x, lshift_sat32(lpc_pred_q10, 4)) */
            window[MAX_LPC_ORDER] =
                window[MAX_LPC_ORDER].saturating_add(lshift_sat32(lpc_pred_q10, 4));

            /* Scale with Gain */
            *frame_i = sat16(sat16(rshift_round(
                smulww(window[MAX_LPC_ORDER], prev_gain_q10[1]),
                8,
            ))) as i16;
        }

        /* Deep PLC: override traditional PLC output with neural concealment */
        #[cfg(feature = "deep-plc")]
        {
            if let Some(lpcnet) = lpcnet
                && lpcnet.loaded
                && self.plc.fs_khz == 16
            {
                let run_deep_plc =
                    self.plc.enable_deep_plc || lpcnet.fec_fill_pos > lpcnet.fec_read_pos;
                if run_deep_plc {
                    let subfr_length = self.subfr_length;
                    for k in (0..self.nb_subfr).step_by(2) {
                        lpcnet.conceal(&mut frame[k * subfr_length..(k + 2) * subfr_length], _arch);
                    }
                    // Reconstruct LPC state from neural PLC output so that
                    // the traditional PLC state stays consistent.
                    let s_lpc_ptr = &mut s_ltp_q14[s_lpc_off..];
                    for _i in 0..self.frame_length {
                        // Upstream scales in float and adds `.5` in double before `floor`.
                        let scaled =
                            f32::from(frame[_i]) * (1 << 24) as f32 / prev_gain_q10[1] as f32;
                        s_lpc_ptr[MAX_LPC_ORDER + _i] =
                            double_to_int(float::floor(0.5 + f64::from(scaled)));
                    }
                } else {
                    let subfr_length = self.subfr_length;
                    for k in (0..self.nb_subfr).step_by(2) {
                        lpcnet.update(&frame[k * subfr_length..(k + 2) * subfr_length]);
                    }
                }
            }
        }

        /* Save LPC state */
        self.s_lpc_q14_buf[..MAX_LPC_ORDER].copy_from_slice(
            &s_ltp_q14
                [s_lpc_off + self.frame_length..s_lpc_off + self.frame_length + MAX_LPC_ORDER],
        );

        /**************************************/
        /* Update states                      */
        /**************************************/
        self.plc.rand_seed = rand_seed;
        self.plc.rand_scale_q14 = rand_scale_q14;
        self.plc.ltp_coef_q14 = b_q14;
        ps_dec_ctrl.pitch_l.fill(lag);
    }

    /// Glues concealed frames with new good received frames.
    ///
    /// Fades in the first frame after a loss if it has more energy than the
    /// concealed one.
    // Upstream C: silk/PLC.c:silk_PLC_glue_frames
    pub(crate) fn glue_frames(&mut self, frame: &mut [i16]) {
        let ps_plc = &mut self.plc;
        if self.loss_cnt != 0 {
            let concealed = sum_sqr_shift(frame);
            ps_plc.conc_energy = concealed.energy;
            ps_plc.conc_energy_shift = concealed.shift;
            ps_plc.last_frame_lost = true;
        } else {
            if ps_plc.last_frame_lost {
                let ShiftedEnergy { mut energy, shift } = sum_sqr_shift(frame);
                if shift > ps_plc.conc_energy_shift {
                    ps_plc.conc_energy >>= shift - ps_plc.conc_energy_shift;
                } else if shift < ps_plc.conc_energy_shift {
                    energy >>= ps_plc.conc_energy_shift - shift;
                }
                if energy > ps_plc.conc_energy {
                    let mut gain_q16: i32;
                    let mut slope_q16: i32;
                    let lz = clz32(ps_plc.conc_energy) - 1;
                    ps_plc.conc_energy <<= lz;
                    energy >>= (24 - lz).max(0);
                    let frac_q24 = ps_plc.conc_energy / (if energy > 1 { energy } else { 1 });
                    gain_q16 = sqrt_approx(frac_q24) << 4;
                    slope_q16 = (((1) << 16) - gain_q16) / frame.len() as i32;
                    // A slope 4 times as steep keeps onsets after DTX.
                    slope_q16 <<= 2;
                    // Deep PLC builds never fade in frames at 16 kHz, even without a model.
                    #[cfg(feature = "deep-plc")]
                    let do_fade = ps_plc.fs_khz != 16;
                    #[cfg(not(feature = "deep-plc"))]
                    let do_fade = true;
                    if do_fade {
                        for sample in frame {
                            *sample = smulwb(gain_q16, i32::from(*sample)) as i16;
                            gain_q16 += slope_q16;
                            if gain_q16 > (1) << 16 {
                                break;
                            }
                        }
                    }
                }
            }
            ps_plc.last_frame_lost = false;
        };
    }
}

// Upstream C: silk/PLC.c:silk_PLC_energy
#[inline]
fn plc_energy(
    exc_q14: &[i32],
    prev_gain_q10: &[i32; 2],
    subfr_length: usize,
    nb_subfr: usize,
) -> [ShiftedEnergy; 2] {
    // Max: 2 * subfr_length(80) = 160
    let mut exc_buf = [0i16; 2 * MAX_SUB_FRAME_LENGTH];
    for k in 0..2 {
        let exc_off = (k + nb_subfr - 2) * subfr_length;
        for _i in 0..subfr_length {
            let val = smulww(exc_q14[_i + exc_off], prev_gain_q10[k]) >> 8;
            exc_buf[k * subfr_length + _i] =
                val.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
    [
        sum_sqr_shift(&exc_buf[..subfr_length]),
        sum_sqr_shift(&exc_buf[subfr_length..2 * subfr_length]),
    ]
}
