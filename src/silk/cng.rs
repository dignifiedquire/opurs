//! Comfort noise generation.
//!
//! Upstream C: `silk/CNG.c`

use crate::silk::{
    constants::{
        CNG_BUF_MASK_MAX, CNG_GAIN_SMTH_Q16, CNG_GAIN_SMTH_THRESHOLD_Q16, CNG_NLSF_SMTH_Q16,
        MAX_FRAME_LENGTH, MAX_LPC_ORDER, TYPE_NO_VOICE_ACTIVITY,
    },
    decoder_state::{DecoderFrameParams, DecoderState},
    fixed_point::{
        lshift_sat32, rand, rshift_round, sat16, smlawb, smultt, smulwb, smulww, sqrt_approx,
    },
    nlsf::nlsf2a,
};

/// Upstream C: silk/structs.h:silk_CNG_struct
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct ComfortNoiseState {
    #[debug(skip)]
    pub cng_exc_buf_q14: [i32; MAX_FRAME_LENGTH],
    #[debug(skip)]
    pub cng_smth_nlsf_q15: [i16; MAX_LPC_ORDER],
    #[debug(skip)]
    pub cng_synth_state: [i32; MAX_LPC_ORDER],
    pub cng_smth_gain_q16: i32,
    pub rand_seed: i32,
    pub fs_khz: i32,
}

impl Default for ComfortNoiseState {
    fn default() -> Self {
        Self {
            cng_exc_buf_q14: [0; 320],
            cng_smth_nlsf_q15: [0; 16],
            cng_synth_state: [0; 16],
            cng_smth_gain_q16: 0,
            rand_seed: 0,
            fs_khz: 0,
        }
    }
}

/// Generates excitation for CNG LPC synthesis
///
/// ```text
/// exc_q14[]       O     CNG excitation signal Q10
/// exc_buf_q14[]   I     Random samples buffer Q10
/// length          I     Length
/// rand_seed       I/O   seed to random index generator
/// ```
#[inline]
/// Upstream C: silk/CNG.c:silk_CNG_exc
fn cng_excitation(exc_q14: &mut [i32], exc_buf_q14: &[i32], rand_seed: &mut i32) {
    let mut exc_mask = CNG_BUF_MASK_MAX;
    while exc_mask > exc_q14.len() as i32 {
        exc_mask >>= 1;
    }

    let mut seed = *rand_seed;
    let mut _i = 0;
    while _i < exc_q14.len() {
        seed = rand(seed);
        let idx = (seed >> 24) & exc_mask;
        debug_assert!(idx >= 0);
        debug_assert!(idx <= CNG_BUF_MASK_MAX);
        exc_q14[_i] = exc_buf_q14[idx as usize];
        _i += 1;
    }
    *rand_seed = seed;
}

impl DecoderState {
    /// Upstream C: silk/CNG.c:silk_CNG_Reset
    pub(crate) fn reset_comfort_noise(&mut self) {
        let nlsf_step_q15 = i32::from(i16::MAX) / (self.lpc_order as i32 + 1);
        let mut nlsf_acc_q15 = 0;
        for _i in 0..self.lpc_order {
            nlsf_acc_q15 += nlsf_step_q15;
            self.cng.cng_smth_nlsf_q15[_i] = nlsf_acc_q15 as i16;
        }
        self.cng.cng_smth_gain_q16 = 0;
        self.cng.rand_seed = 3176576;
    }

    /// Updates CNG estimate, and applies the CNG when packet was lost
    ///
    /// ```text
    /// ps_dec         I/O   Decoder state
    /// ps_dec_ctrl     I/O   Decoder control
    /// frame[]       I/O   Signal
    /// length        I     Length of residual
    /// ```
    #[inline]
    /// Upstream C: silk/CNG.c:silk_CNG
    pub(crate) fn add_comfort_noise(
        &mut self,
        ps_dec_ctrl: &mut DecoderFrameParams,
        frame: &mut [i16],
    ) {
        if self.fs_khz != self.cng.fs_khz {
            /* Reset state */
            self.reset_comfort_noise();

            self.cng.fs_khz = self.fs_khz;
        }
        let ps_cng: &mut ComfortNoiseState = &mut self.cng;
        if self.loss_cnt == 0 && self.prev_signal_type == TYPE_NO_VOICE_ACTIVITY {
            /* Update CNG parameters */

            /* Smoothing of LSF's  */
            for _i in 0..self.lpc_order {
                ps_cng.cng_smth_nlsf_q15[_i] += smulwb(
                    i32::from(self.prev_nlsf_q15[_i]) - i32::from(ps_cng.cng_smth_nlsf_q15[_i]),
                    CNG_NLSF_SMTH_Q16,
                ) as i16;
            }
            /* Find the subframe with the highest gain */
            let mut max_gain_q16 = 0;
            let mut subfr = 0;

            for _i in 0..self.nb_subfr {
                if ps_dec_ctrl.gains_q16[_i] > max_gain_q16 {
                    max_gain_q16 = ps_dec_ctrl.gains_q16[_i];
                    subfr = _i;
                }
            }
            /* Update CNG excitation buffer with excitation from this subframe */
            ps_cng.cng_exc_buf_q14.copy_within(
                0..(self.nb_subfr - 1) * self.subfr_length,
                self.subfr_length,
            );
            ps_cng.cng_exc_buf_q14[..self.subfr_length]
                .copy_from_slice(&self.exc_q14[subfr * self.subfr_length..][..self.subfr_length]);

            /* Smooth gains */
            for _i in 0..self.nb_subfr {
                ps_cng.cng_smth_gain_q16 += smulwb(
                    ps_dec_ctrl.gains_q16[_i] - ps_cng.cng_smth_gain_q16,
                    CNG_GAIN_SMTH_Q16,
                );
                if smulww(ps_cng.cng_smth_gain_q16, CNG_GAIN_SMTH_THRESHOLD_Q16)
                    > ps_dec_ctrl.gains_q16[_i]
                {
                    ps_cng.cng_smth_gain_q16 = ps_dec_ctrl.gains_q16[_i];
                }
            }
        }

        /* Add CNG when packet is lost or during DTX */
        if self.loss_cnt != 0 {
            // Max: frame_length(320) + MAX_LPC_ORDER(16) = 336
            let mut cng_sig_q14 = [0i32; MAX_FRAME_LENGTH + MAX_LPC_ORDER];

            /* Generate CNG excitation */
            let mut gain_q16 = smulww(
                i32::from(self.plc.rand_scale_q14),
                self.plc.prev_gain_q16[1],
            );
            if gain_q16 >= (1 << 21) || ps_cng.cng_smth_gain_q16 > (1 << 23) {
                gain_q16 = smultt(gain_q16, gain_q16);
                gain_q16 =
                    smultt(ps_cng.cng_smth_gain_q16, ps_cng.cng_smth_gain_q16) - (gain_q16 << 5);
                gain_q16 = sqrt_approx(gain_q16) << 16;
            } else {
                gain_q16 = smulww(gain_q16, gain_q16);
                gain_q16 =
                    smulww(ps_cng.cng_smth_gain_q16, ps_cng.cng_smth_gain_q16) - (gain_q16 << 5);
                gain_q16 = sqrt_approx(gain_q16) << 8;
            }
            let gain_q10 = gain_q16 >> 6;
            cng_excitation(
                &mut cng_sig_q14[MAX_LPC_ORDER..MAX_LPC_ORDER + frame.len()],
                &ps_cng.cng_exc_buf_q14[..frame.len()],
                &mut ps_cng.rand_seed,
            );

            let mut a_q12: [i16; MAX_LPC_ORDER] = [0; 16];

            /* Convert CNG nlsf to filter representation */
            nlsf2a(
                &mut a_q12[..self.lpc_order],
                &ps_cng.cng_smth_nlsf_q15[..self.lpc_order],
                self.arch,
            );

            /* Generate CNG signal, by synthesis filtering */
            cng_sig_q14[..MAX_LPC_ORDER].copy_from_slice(&ps_cng.cng_synth_state);
            debug_assert!(self.lpc_order == 10 || self.lpc_order == 16);
            for _i in 0..frame.len() {
                /* Avoids introducing a bias because smlawb() always rounds to -inf */
                let mut lpc_pred_q10 = self.lpc_order as i32 >> 1;
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 1],
                    i32::from(a_q12[0]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 2],
                    i32::from(a_q12[1]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 3],
                    i32::from(a_q12[2]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 4],
                    i32::from(a_q12[3]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 5],
                    i32::from(a_q12[4]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 6],
                    i32::from(a_q12[5]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 7],
                    i32::from(a_q12[6]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 8],
                    i32::from(a_q12[7]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 9],
                    i32::from(a_q12[8]),
                );
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    cng_sig_q14[MAX_LPC_ORDER + _i - 10],
                    i32::from(a_q12[9]),
                );
                if self.lpc_order == 16 {
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 11],
                        i32::from(a_q12[10]),
                    );
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 12],
                        i32::from(a_q12[11]),
                    );
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 13],
                        i32::from(a_q12[12]),
                    );
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 14],
                        i32::from(a_q12[13]),
                    );
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 15],
                        i32::from(a_q12[14]),
                    );
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + _i - 16],
                        i32::from(a_q12[15]),
                    );
                }

                /* Update states */
                cng_sig_q14[MAX_LPC_ORDER + _i] =
                    cng_sig_q14[MAX_LPC_ORDER + _i].saturating_add(lshift_sat32(lpc_pred_q10, 4));

                /* Scale with Gain and add to input signal */
                frame[_i] = frame[_i].saturating_add(sat16(rshift_round(
                    smulww(cng_sig_q14[MAX_LPC_ORDER + _i], gain_q10),
                    8,
                )) as i16);
            }
            ps_cng
                .cng_synth_state
                .copy_from_slice(&cng_sig_q14[frame.len()..][..MAX_LPC_ORDER]);
        } else {
            ps_cng.cng_synth_state[..self.lpc_order].fill(0);
        };
    }
}
