//! Voice activity detection.
// Upstream C: `silk/VAD.c`
// Upstream C: `silk/ana_filt_bank_1.c`

use bytemuck::Zeroable;

#[cfg(not(feature = "simd"))]
use crate::arch::Arch;
#[cfg(feature = "simd")]
use crate::silk::simd::vad_energy;
use crate::silk::{
    constants::{
        VAD_INTERNAL_SUBFRAMES, VAD_N_BANDS, VAD_NEGATIVE_OFFSET_Q5,
        VAD_NOISE_LEVEL_SMOOTH_COEF_Q16,
    },
    encoder_state::CommonEncoderState,
    fixed_point::{
        lin2log, rshift_round, sat16, sigm_q15, smlawb, smulbb, smulwb, smulww, sqrt_approx,
    },
};

const TILT_WEIGHTS: [i32; 4] = [30000, 6000, -(12000), -(12000)];

/// Coefficient of the first-order allpass filter for odd input samples, in Q16.
const A_FB1_20: i16 = ((5394) << 1) as i16;
/// Coefficient of the first-order allpass filter for even input samples, in Q16.
///
/// It is less by 1 to fit into 16 bits.
const A_FB1_21: i16 = -24290_i16;

/// Decision of the voice activity detector of the Opus encoder.
// Upstream C: silk/define.h:VAD_NO_DECISION
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(i8)]
pub enum OpusActivity {
    Undecided = -1,
    Inactive = 0,
    Active = 1,
}

impl From<bool> for OpusActivity {
    fn from(active: bool) -> Self {
        if active { Self::Active } else { Self::Inactive }
    }
}

// Upstream C: silk/structs.h:silk_VAD_state
#[derive(Copy, Clone, derive_more::Debug, Default, Zeroable)]
#[repr(C)]
pub struct VadState {
    /// Analysis filterbank state: 0-8 kHz, at an internal sample rate of 16 kHz.
    #[debug(skip)]
    pub ana_state: [i32; 2],
    /// Analysis filterbank state: 0-4 kHz, at an internal sample rate of 16 kHz.
    #[debug(skip)]
    pub ana_state1: [i32; 2],
    /// Analysis filterbank state: 0-2 kHz, at an internal sample rate of 16 kHz.
    #[debug(skip)]
    pub ana_state2: [i32; 2],
    pub x_nrg_subfr: [i32; 4],
    pub nrg_ratio_smth_q8: [i32; 4],
    /// State of differentiator in the lowest band.
    #[debug(skip)]
    pub hp_state: i16,
    /// Noise energy level in each band.
    pub nl: [i32; 4],
    /// Inverse noise energy level in each band, smoothed and scaled to `i32::MAX / nl`.
    pub inv_nl: [i32; 4],
    pub noise_level_bias: [i32; 4],
    /// Frame counter used in the initial phase, up to 1000 frames.
    ///
    /// This is 20 s at 20 ms each. Until then, the adaptation of the noise
    /// levels has a minimum speed.
    pub counter: i32,
}

impl VadState {
    // Upstream C: silk/VAD.c:silk_VAD_Init
    pub(crate) fn reset(&mut self) {
        *self = Default::default();
        // The noise levels fall from band to band, roughly as in pink noise.
        for b in 0..VAD_N_BANDS {
            self.noise_level_bias[b] = (50 / (b as i32 + 1)).max(1);
        }
        for b in 0..VAD_N_BANDS {
            self.nl[b] = 100 * self.noise_level_bias[b];
            self.inv_nl[b] = 0x7fffffff / self.nl[b];
        }
        self.counter = 15;
        for b in 0..VAD_N_BANDS {
            // This is 20 dB.
            self.nrg_ratio_smth_q8[b] = 100 * 256;
        }
    }

    // Upstream C: silk/VAD.c:silk_VAD_GetNoiseLevels
    #[inline]
    fn update_noise_levels(&mut self, p_x: &[i32; 4]) {
        let mut nl: i32;
        let mut nrg: i32;
        let mut inv_nrg: i32;
        let mut coef: i32;
        let min_coef: i32;
        if self.counter < 1000 {
            min_coef = 0x7fff / ((self.counter >> 4) + 1);
            self.counter += 1;
        } else {
            min_coef = 0;
        }
        for k in 0..VAD_N_BANDS {
            nl = self.nl[k];
            nrg = if (p_x[k] as u32).wrapping_add(self.noise_level_bias[k] as u32) & 0x80000000_u32
                != 0
            {
                i32::MAX
            } else {
                p_x[k] + self.noise_level_bias[k]
            };
            inv_nrg = 0x7fffffff / nrg;
            // A band with much more energy than the noise probably holds speech, so its level
            // adapts less.
            if nrg > (nl << 3) {
                coef = VAD_NOISE_LEVEL_SMOOTH_COEF_Q16 >> 3;
            } else if nrg < nl {
                coef = VAD_NOISE_LEVEL_SMOOTH_COEF_Q16;
            } else {
                coef = smulwb(smulww(inv_nrg, nl), VAD_NOISE_LEVEL_SMOOTH_COEF_Q16 << 1);
            }
            coef = coef.max(min_coef);
            self.inv_nl[k] = smlawb(self.inv_nl[k], inv_nrg - self.inv_nl[k], coef);
            nl = 0x7fffffff / self.inv_nl[k];
            // Leaves 7 bits of headroom.
            nl = if nl < 0xffffff { nl } else { 0xffffff };
            self.nl[k] = nl;
        }
    }
}

/// Returns the sum of `(sample >> 3)^2`, without overflow for up to 127 samples.
#[must_use]
pub fn vad_energy_scalar(x: &[i16]) -> i32 {
    let mut sum: i32 = 0;
    for &sample in x {
        let x_tmp = i32::from(sample) >> 3;
        sum += smulbb(x_tmp, x_tmp);
    }
    sum
}

#[cfg(not(feature = "simd"))]
fn vad_energy(x: &[i16], _arch: Arch) -> i32 {
    vad_energy_scalar(x)
}

impl CommonEncoderState {
    // Upstream C: silk/VAD.c:silk_VAD_GetSA_Q8_c
    pub(crate) fn estimate_speech_activity(&mut self, p_in: &[i16]) {
        let mut sa_q15: i32;

        let mut input_tilt: i32;

        let mut decimated_framelength: usize;
        let mut dec_subframe_length: usize;
        let mut dec_subframe_offset: usize;
        let mut snr_q7: i32;
        let mut sum_squared: i32 = 0;
        let mut smooth_coef_q16: i32;

        let mut xnrg: [i32; 4] = [0; 4];
        let mut nrg_to_noise_ratio_q8: [i32; 4] = [0; 4];
        let mut speech_nrg: i32;
        let mut x_offset = [0; 4];
        let ps_silk_vad: &mut VadState = &mut self.vad;
        debug_assert!(5 * 4 * 16 >= self.frame_length);
        debug_assert!(self.frame_length <= 512);
        debug_assert!(self.frame_length == 8 * (self.frame_length >> 3));
        let decimated_framelength1 = self.frame_length / 2;
        let decimated_framelength2 = self.frame_length / 4;
        decimated_framelength = self.frame_length / 8;
        // At 16 kHz, the bands are 0 to 1, 1 to 2, 2 to 4 and 4 to 8 kHz. The gap after the first
        // one is scratch space for the earlier splits.
        x_offset[0_usize] = 0;
        x_offset[1_usize] = decimated_framelength + decimated_framelength2;
        x_offset[2_usize] = x_offset[1_usize] + decimated_framelength;
        x_offset[3_usize] = x_offset[2_usize] + decimated_framelength2;
        let vla = x_offset[3_usize] + decimated_framelength1;
        // frame_length <= 512 → vla max = 640
        const MAX_X_VAD: usize = 640;
        debug_assert!(vla <= MAX_X_VAD);
        let mut x = [0i16; MAX_X_VAD];
        // First call: p_in -> x[0..] and x[x_offset[3]..] — no aliasing with input
        {
            let (out_l, rest) = x.split_at_mut(x_offset[3]);
            ana_filt_bank_1(
                &p_in[..self.frame_length],
                &mut ps_silk_vad.ana_state,
                out_l,
                rest,
            );
        }
        // Second/third calls: in-place decimation. The filter reads in_0[2*k] and
        // in_0[2*k+1] before writing out_l[k], so in-place is safe.
        // Copy input to temp buffer to avoid aliasing.
        {
            // decimated_framelength1 max: 256
            let mut tmp_in = [0i16; 256];
            tmp_in[..decimated_framelength1].copy_from_slice(&x[..decimated_framelength1]);
            let (out_l, rest) = x.split_at_mut(x_offset[2]);
            ana_filt_bank_1(
                &tmp_in,
                &mut ps_silk_vad.ana_state1,
                &mut out_l[..decimated_framelength2],
                &mut rest[..decimated_framelength2],
            );
        }
        {
            // decimated_framelength2 max: 128
            let mut tmp_in = [0i16; 128];
            tmp_in[..decimated_framelength2].copy_from_slice(&x[..decimated_framelength2]);
            let (out_l, rest) = x.split_at_mut(x_offset[1]);
            ana_filt_bank_1(
                &tmp_in,
                &mut ps_silk_vad.ana_state2,
                &mut out_l[..decimated_framelength],
                &mut rest[..decimated_framelength],
            );
        }
        x[decimated_framelength - 1] = (i32::from(x[decimated_framelength - 1]) >> 1) as i16;
        let hpstate_tmp: i16 = x[decimated_framelength - 1];
        for _i in (1..decimated_framelength).rev() {
            x[_i - 1] = (i32::from(x[_i - 1]) >> 1) as i16;
            x[_i] = (i32::from(x[_i]) - i32::from(x[_i - 1])) as i16;
        }
        x[0] = (i32::from(x[0]) - i32::from(ps_silk_vad.hp_state)) as i16;
        ps_silk_vad.hp_state = hpstate_tmp;
        for b in 0..VAD_N_BANDS {
            decimated_framelength = self.frame_length >> (4 - b).min(4 - 1);
            dec_subframe_length = decimated_framelength >> 2;
            dec_subframe_offset = 0;
            xnrg[b] = ps_silk_vad.x_nrg_subfr[b];
            for s in 0..VAD_INTERNAL_SUBFRAMES {
                {
                    let start = x_offset[b] + dec_subframe_offset;
                    let end = start + dec_subframe_length;
                    sum_squared = vad_energy(&x[start..end], self.arch);
                }
                if s < VAD_INTERNAL_SUBFRAMES - 1 {
                    xnrg[b] = if (xnrg[b] as u32).wrapping_add(sum_squared as u32) & 0x80000000_u32
                        != 0
                    {
                        i32::MAX
                    } else {
                        xnrg[b] + sum_squared
                    };
                } else {
                    xnrg[b] = if (xnrg[b] as u32).wrapping_add((sum_squared >> 1) as u32)
                        & 0x80000000_u32
                        != 0
                    {
                        i32::MAX
                    } else {
                        xnrg[b] + (sum_squared >> 1)
                    };
                }
                dec_subframe_offset += dec_subframe_length;
            }
            ps_silk_vad.x_nrg_subfr[b] = sum_squared;
        }
        ps_silk_vad.update_noise_levels(&xnrg);
        sum_squared = 0;
        input_tilt = 0;
        for b in 0..VAD_N_BANDS {
            speech_nrg = xnrg[b] - ps_silk_vad.nl[b];
            if speech_nrg > 0 {
                if xnrg[b] as u32 & 0xff800000_u32 == 0 {
                    nrg_to_noise_ratio_q8[b] = (xnrg[b] << 8) / (ps_silk_vad.nl[b] + 1);
                } else {
                    nrg_to_noise_ratio_q8[b] = xnrg[b] / ((ps_silk_vad.nl[b] >> 8) + 1);
                }
                snr_q7 = lin2log(nrg_to_noise_ratio_q8[b]) - 8 * 128;
                sum_squared += smulbb(snr_q7, snr_q7);
                if speech_nrg < (1) << 20 {
                    snr_q7 = smulwb(sqrt_approx(speech_nrg) << 6, snr_q7);
                }
                input_tilt = smlawb(input_tilt, TILT_WEIGHTS[b], snr_q7);
            } else {
                nrg_to_noise_ratio_q8[b] = 256;
            }
        }
        // The sum is in Q14, so its root is in Q7. A factor of 2 in energy is 3 dB.
        sum_squared /= 4;
        let p_snr_db_q7: i32 = i32::from((3 * sqrt_approx(sum_squared)) as i16);
        sa_q15 = sigm_q15(smulwb(45000, p_snr_db_q7) - VAD_NEGATIVE_OFFSET_Q5);
        self.input_tilt_q15 = (sigm_q15(input_tilt) - 16384) << 1;
        speech_nrg = 0;
        for b in 0..VAD_N_BANDS {
            speech_nrg += (b as i32 + 1) * ((xnrg[b] - ps_silk_vad.nl[b]) >> 4);
        }
        if self.frame_length == 20 * self.fs_khz {
            speech_nrg >>= 1;
        }
        if speech_nrg <= 0 {
            sa_q15 >>= 1;
        } else if speech_nrg < 16384 {
            speech_nrg <<= 16;
            speech_nrg = sqrt_approx(speech_nrg);
            sa_q15 = smulwb(32768 + speech_nrg, sa_q15);
        }
        self.speech_activity_q8 = (sa_q15 >> 7).min(i32::from(u8::MAX));
        smooth_coef_q16 = smulwb(4096, smulwb(sa_q15, sa_q15));
        if self.frame_length == 10 * self.fs_khz {
            smooth_coef_q16 >>= 1;
        }
        for b in 0..VAD_N_BANDS {
            ps_silk_vad.nrg_ratio_smth_q8[b] = smlawb(
                ps_silk_vad.nrg_ratio_smth_q8[b],
                nrg_to_noise_ratio_q8[b] - ps_silk_vad.nrg_ratio_smth_q8[b],
                smooth_coef_q16,
            );
            snr_q7 = 3 * (lin2log(ps_silk_vad.nrg_ratio_smth_q8[b]) - 8 * 128);
            self.input_quality_bands_q15[b] = sigm_q15((snr_q7 - 16 * 128) >> 4);
        }
    }
}

/// Splits signal into two decimated bands using first-order allpass filters.
///
/// `s` holds the state in Q10.
// Upstream C: silk/ana_filt_bank_1.c:silk_ana_filt_bank_1
fn ana_filt_bank_1(in_0: &[i16], s: &mut [i32], out_l: &mut [i16], out_h: &mut [i16]) {
    let (mut s0, mut s1) = (s[0], s[1]);
    for ((pair, out_l), out_h) in in_0.chunks_exact(2).zip(out_l).zip(out_h) {
        /* All-pass section for even input sample */
        let in32 = i32::from(pair[0]) << 10;
        let y = in32 - s0;
        let x = smlawb(y, y, i32::from(A_FB1_21));
        let out_1 = s0 + x;
        s0 = in32 + x;

        /* All-pass section for odd input sample, and add to output of previous section */
        let in32 = i32::from(pair[1]) << 10;
        let y = in32 - s1;
        let x = smulwb(y, i32::from(A_FB1_20));
        let out_2 = s1 + x;
        s1 = in32 + x;

        /* Add/subtract, convert back to int16 and store to output */
        *out_l = sat16(rshift_round(out_2 + out_1, 11)) as i16;
        *out_h = sat16(rshift_round(out_2 - out_1, 11)) as i16;
    }
    s[..2].copy_from_slice(&[s0, s1]);
}
