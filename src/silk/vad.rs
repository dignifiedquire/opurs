//! Voice activity detection.
//!
//! Upstream C: `silk/VAD.c`
//! Upstream C: `silk/ana_filt_bank_1.c`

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
    fixed_point::{lin2log, rshift_round, sat16, sigm_q15, smlawb, smulwb, sqrt_approx},
};

const TILT_WEIGHTS: [i32; 4] = [30000, 6000, -(12000), -(12000)];

const A_FB1_20: i16 = ((5394) << 1) as i16;
const A_FB1_21: i16 = -24290_i16;

/// Upstream C: silk/structs.h:silk_VAD_state
#[derive(Copy, Clone, derive_more::Debug, Default)]
#[repr(C)]
pub(crate) struct VadState {
    #[debug(skip)]
    pub ana_state: [i32; 2],
    #[debug(skip)]
    pub ana_state1: [i32; 2],
    #[debug(skip)]
    pub ana_state2: [i32; 2],
    pub x_nrg_subfr: [i32; 4],
    pub nrg_ratio_smth_q8: [i32; 4],
    #[debug(skip)]
    pub hp_state: i16,
    pub nl: [i32; 4],
    pub inv_nl: [i32; 4],
    pub noise_level_bias: [i32; 4],
    pub counter: i32,
}

impl VadState {
    /// Upstream C: silk/VAD.c:silk_VAD_Init
    pub(crate) fn reset(&mut self) {
        let mut b: i32;
        *self = Default::default();
        b = 0;
        while b < VAD_N_BANDS {
            self.noise_level_bias[b as usize] = (50 / (b + 1)).max(1);
            b += 1;
        }
        b = 0;
        while b < VAD_N_BANDS {
            self.nl[b as usize] = 100 * self.noise_level_bias[b as usize];
            self.inv_nl[b as usize] = 0x7fffffff / self.nl[b as usize];
            b += 1;
        }
        self.counter = 15;
        b = 0;
        while b < VAD_N_BANDS {
            self.nrg_ratio_smth_q8[b as usize] = 100 * 256;
            b += 1;
        }
    }

    /// Upstream C: silk/VAD.c:silk_VAD_GetNoiseLevels
    #[inline]
    fn update_noise_levels(&mut self, p_x: &[i32; 4]) {
        let mut k: i32;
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
        k = 0;
        while k < VAD_N_BANDS {
            nl = self.nl[k as usize];
            nrg = if (p_x[k as usize] as u32).wrapping_add(self.noise_level_bias[k as usize] as u32)
                & 0x80000000_u32
                != 0
            {
                i32::MAX
            } else {
                p_x[k as usize] + self.noise_level_bias[k as usize]
            };
            inv_nrg = 0x7fffffff / nrg;
            if nrg > ((nl as u32) << 3) as i32 {
                coef = VAD_NOISE_LEVEL_SMOOTH_COEF_Q16 >> 3;
            } else if nrg < nl {
                coef = VAD_NOISE_LEVEL_SMOOTH_COEF_Q16;
            } else {
                coef = ((i64::from(((i64::from(inv_nrg) * i64::from(nl)) >> 16) as i32)
                    * i64::from(((1024) << 1) as i16))
                    >> 16) as i32;
            }
            coef = coef.max(min_coef);
            self.inv_nl[k as usize] = (i64::from(self.inv_nl[k as usize])
                + ((i64::from(inv_nrg - self.inv_nl[k as usize]) * i64::from(coef as i16)) >> 16))
                as i32;
            nl = 0x7fffffff / self.inv_nl[k as usize];
            nl = if nl < 0xffffff { nl } else { 0xffffff };
            self.nl[k as usize] = nl;
            k += 1;
        }
    }
}

/// Scalar implementation of VAD energy accumulation.
#[must_use]
pub fn vad_energy_scalar(x: &[i16]) -> i32 {
    let mut sum: i32 = 0;
    for &sample in x {
        let x_tmp = i32::from(sample) >> 3;
        sum += i32::from(x_tmp as i16) * i32::from(x_tmp as i16);
    }
    sum
}

#[cfg(not(feature = "simd"))]
fn vad_energy(x: &[i16], _arch: Arch) -> i32 {
    vad_energy_scalar(x)
}

impl CommonEncoderState {
    /// Upstream C: silk/VAD.c:silk_VAD_GetSA_Q8_c
    pub(crate) fn estimate_speech_activity(&mut self, p_in: &[i16]) {
        let mut sa_q15: i32;

        let mut input_tilt: i32;

        let mut decimated_framelength: i32;
        let mut dec_subframe_length: i32;
        let mut dec_subframe_offset: i32;
        let mut snr_q7: i32;
        let mut _i: i32;
        let mut b: i32;
        let mut s: i32;
        let mut sum_squared: i32 = 0;
        let mut smooth_coef_q16: i32;

        let mut xnrg: [i32; 4] = [0; 4];
        let mut nrg_to_noise_ratio_q8: [i32; 4] = [0; 4];
        let mut speech_nrg: i32;
        let mut x_offset: [i32; 4] = [0; 4];
        let ps_silk_vad: &mut VadState = &mut self.vad;
        debug_assert!(5 * 4 * 16 >= self.frame_length);
        debug_assert!(self.frame_length <= 512);
        debug_assert!(self.frame_length == 8 * (self.frame_length >> 3));
        let decimated_framelength1: i32 = self.frame_length as i32 / 2;
        let decimated_framelength2: i32 = self.frame_length as i32 / 4;
        decimated_framelength = self.frame_length as i32 / 8;
        x_offset[0_usize] = 0;
        x_offset[1_usize] = decimated_framelength + decimated_framelength2;
        x_offset[2_usize] = x_offset[1_usize] + decimated_framelength;
        x_offset[3_usize] = x_offset[2_usize] + decimated_framelength2;
        let vla = (x_offset[3_usize] + decimated_framelength1) as usize;
        // frame_length <= 512 → vla max = 640
        const MAX_X_VAD: usize = 640;
        debug_assert!(vla <= MAX_X_VAD);
        let mut x = [0i16; MAX_X_VAD];
        // First call: p_in -> x[0..] and x[x_offset[3]..] — no aliasing with input
        {
            let (out_l, rest) = x.split_at_mut(x_offset[3] as usize);
            ana_filt_bank_1(
                &p_in[..self.frame_length],
                &mut ps_silk_vad.ana_state,
                out_l,
                rest,
                self.frame_length as i32,
            );
        }
        // Second/third calls: in-place decimation. The filter reads in_0[2*k] and
        // in_0[2*k+1] before writing out_l[k], so in-place is safe.
        // Copy input to temp buffer to avoid aliasing.
        {
            // decimated_framelength1 max: 256
            let mut tmp_in = [0i16; 256];
            tmp_in[..decimated_framelength1 as usize]
                .copy_from_slice(&x[..decimated_framelength1 as usize]);
            let (out_l, rest) = x.split_at_mut(x_offset[2] as usize);
            ana_filt_bank_1(
                &tmp_in,
                &mut ps_silk_vad.ana_state1,
                &mut out_l[..decimated_framelength2 as usize],
                &mut rest[..decimated_framelength2 as usize],
                decimated_framelength1,
            );
        }
        {
            // decimated_framelength2 max: 128
            let mut tmp_in = [0i16; 128];
            tmp_in[..decimated_framelength2 as usize]
                .copy_from_slice(&x[..decimated_framelength2 as usize]);
            let (out_l, rest) = x.split_at_mut(x_offset[1] as usize);
            ana_filt_bank_1(
                &tmp_in,
                &mut ps_silk_vad.ana_state2,
                &mut out_l[..decimated_framelength as usize],
                &mut rest[..decimated_framelength as usize],
                decimated_framelength2,
            );
        }
        x[(decimated_framelength - 1) as usize] =
            (i32::from(x[(decimated_framelength - 1) as usize]) >> 1) as i16;
        let hpstate_tmp: i16 = x[(decimated_framelength - 1) as usize];
        _i = decimated_framelength - 1;
        while _i > 0 {
            x[(_i - 1) as usize] = (i32::from(x[(_i - 1) as usize]) >> 1) as i16;
            x[_i as usize] = (i32::from(x[_i as usize]) - i32::from(x[(_i - 1) as usize])) as i16;
            _i -= 1;
        }
        x[0] = (i32::from(x[0]) - i32::from(ps_silk_vad.hp_state)) as i16;
        ps_silk_vad.hp_state = hpstate_tmp;
        b = 0;
        while b < VAD_N_BANDS {
            decimated_framelength = self.frame_length as i32 >> (4 - b).min(4 - 1);
            dec_subframe_length = decimated_framelength >> 2;
            dec_subframe_offset = 0;
            xnrg[b as usize] = ps_silk_vad.x_nrg_subfr[b as usize];
            s = 0;
            while s < VAD_INTERNAL_SUBFRAMES {
                {
                    let start = (x_offset[b as usize] + dec_subframe_offset) as usize;
                    let end = start + dec_subframe_length as usize;
                    sum_squared = vad_energy(&x[start..end], self.arch);
                }
                if s < VAD_INTERNAL_SUBFRAMES - 1 {
                    xnrg[b as usize] = if (xnrg[b as usize] as u32).wrapping_add(sum_squared as u32)
                        & 0x80000000_u32
                        != 0
                    {
                        i32::MAX
                    } else {
                        xnrg[b as usize] + sum_squared
                    };
                } else {
                    xnrg[b as usize] = if (xnrg[b as usize] as u32)
                        .wrapping_add((sum_squared >> 1) as u32)
                        & 0x80000000_u32
                        != 0
                    {
                        i32::MAX
                    } else {
                        xnrg[b as usize] + (sum_squared >> 1)
                    };
                }
                dec_subframe_offset += dec_subframe_length;
                s += 1;
            }
            ps_silk_vad.x_nrg_subfr[b as usize] = sum_squared;
            b += 1;
        }
        ps_silk_vad.update_noise_levels(&xnrg);
        sum_squared = 0;
        input_tilt = 0;
        b = 0;
        while b < VAD_N_BANDS {
            speech_nrg = xnrg[b as usize] - ps_silk_vad.nl[b as usize];
            if speech_nrg > 0 {
                if xnrg[b as usize] as u32 & 0xff800000_u32 == 0 {
                    nrg_to_noise_ratio_q8[b as usize] =
                        ((xnrg[b as usize] as u32) << 8) as i32 / (ps_silk_vad.nl[b as usize] + 1);
                } else {
                    nrg_to_noise_ratio_q8[b as usize] =
                        xnrg[b as usize] / ((ps_silk_vad.nl[b as usize] >> 8) + 1);
                }
                snr_q7 = lin2log(nrg_to_noise_ratio_q8[b as usize]) - 8 * 128;
                sum_squared += i32::from(snr_q7 as i16) * i32::from(snr_q7 as i16);
                if speech_nrg < (1) << 20 {
                    snr_q7 = ((i64::from(((sqrt_approx(speech_nrg) as u32) << 6) as i32)
                        * i64::from(snr_q7 as i16))
                        >> 16) as i32;
                }
                input_tilt = (i64::from(input_tilt)
                    + ((i64::from(TILT_WEIGHTS[b as usize]) * i64::from(snr_q7 as i16)) >> 16))
                    as i32;
            } else {
                nrg_to_noise_ratio_q8[b as usize] = 256;
            }
            b += 1;
        }
        sum_squared /= 4;
        let p_snr_db_q7: i32 = i32::from((3 * sqrt_approx(sum_squared)) as i16);
        sa_q15 = sigm_q15(
            ((45000 * i64::from(p_snr_db_q7 as i16)) >> 16) as i32 - VAD_NEGATIVE_OFFSET_Q5,
        );
        self.input_tilt_q15 = (((sigm_q15(input_tilt) - 16384) as u32) << 1) as i32;
        speech_nrg = 0;
        b = 0;
        while b < VAD_N_BANDS {
            speech_nrg += (b + 1) * ((xnrg[b as usize] - ps_silk_vad.nl[b as usize]) >> 4);
            b += 1;
        }
        if self.frame_length as i32 == 20 * self.fs_khz {
            speech_nrg >>= 1;
        }
        if speech_nrg <= 0 {
            sa_q15 >>= 1;
        } else if speech_nrg < 16384 {
            speech_nrg = ((speech_nrg as u32) << 16) as i32;
            speech_nrg = sqrt_approx(speech_nrg);
            sa_q15 = ((i64::from(32768 + speech_nrg) * i64::from(sa_q15 as i16)) >> 16) as i32;
        }
        self.speech_activity_q8 = (sa_q15 >> 7).min(i32::from(u8::MAX));
        smooth_coef_q16 = ((4096
            * i64::from(((i64::from(sa_q15) * i64::from(sa_q15 as i16)) >> 16) as i32 as i16))
            >> 16) as i32;
        if self.frame_length as i32 == 10 * self.fs_khz {
            smooth_coef_q16 >>= 1;
        }
        b = 0;
        while b < VAD_N_BANDS {
            ps_silk_vad.nrg_ratio_smth_q8[b as usize] =
                (i64::from(ps_silk_vad.nrg_ratio_smth_q8[b as usize])
                    + ((i64::from(
                        nrg_to_noise_ratio_q8[b as usize]
                            - ps_silk_vad.nrg_ratio_smth_q8[b as usize],
                    ) * i64::from(smooth_coef_q16 as i16))
                        >> 16)) as i32;
            snr_q7 = 3 * (lin2log(ps_silk_vad.nrg_ratio_smth_q8[b as usize]) - 8 * 128);
            self.input_quality_bands_q15[b as usize] = sigm_q15((snr_q7 - 16 * 128) >> 4);
            b += 1;
        }
    }
}

/// Upstream C: silk/ana_filt_bank_1.c:silk_ana_filt_bank_1
fn ana_filt_bank_1(in_0: &[i16], s: &mut [i32], out_l: &mut [i16], out_h: &mut [i16], n: i32) {
    let n2 = (n >> 1) as usize;
    let (mut s0, mut s1) = (s[0], s[1]);
    for ((pair, out_l), out_h) in in_0
        .chunks_exact(2)
        .zip(&mut out_l[..n2])
        .zip(&mut out_h[..n2])
    {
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
