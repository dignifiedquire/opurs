//! Noise shaping analysis.
//!
//! Upstream C: `silk/float/noise_shape_analysis_FLP.c`
//! Upstream C: `silk/float/warped_autocorrelation_FLP.c`
//! Upstream C: `silk/float/apply_sine_window_FLP.c`

use std::{
    array,
    f32::consts::PI,
    iter, mem,
    ops::{Add, Mul, Sub},
};

use crate::{
    celt::math::sqrt,
    silk::{
        constants::{
            MAX_NB_SUBFR, MAX_SHAPE_LPC_ORDER, MIN_QGAIN_DB, SHAPE_LPC_WIN_MAX, USE_HARM_SHAPING,
        },
        float::{
            encoder_state::{EncoderFrameParams, EncoderState, ShapeState},
            lpc::{bwexpander, k2a, schur},
            math::{autocorrelation, exp2, log2, sigmoid, vector_energy},
        },
        indices::{QuantOffsetType, SignalType},
        tuning_parameters::{
            BANDWIDTH_EXPANSION, BG_SNR_DECR_DB, ENERGY_VARIATION_THRESHOLD_QNT_OFFSET,
            FIND_PITCH_WHITE_NOISE_FRACTION, HARM_HP_NOISE_COEF, HARM_SNR_INCR_DB,
            HARMONIC_SHAPING, HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING, HP_NOISE_COEF,
            LOW_FREQ_SHAPING, LOW_QUALITY_LOW_FREQ_SHAPING_DECR, SHAPE_WHITE_NOISE_FRACTION,
            SUBFR_SMTH_COEF,
        },
    },
};

/// The number of samples filtered in each pass over the allpass sections.
const SAMPLES_PER_PASS: usize = 4;

/// The longest slope of a window, 6 ms at 16 kHz.
const MAX_LENGTH: usize = 96;

/// Upstream C: silk/float/noise_shape_analysis_FLP.c:warped_gain
#[inline]
#[must_use]
fn warped_gain(coefs: &[f32], mut lambda: f32, order: i32) -> f32 {
    let mut _i: i32;
    let mut gain: f32;
    lambda = -lambda;
    gain = coefs[(order - 1) as usize];
    _i = order - 2;
    while _i >= 0 {
        gain = lambda * gain + coefs[_i as usize];
        _i -= 1;
    }
    1.0f32 / (1.0f32 - lambda * gain)
}

/// Upstream C: silk/float/noise_shape_analysis_FLP.c:warped_true2monic_coefs
#[inline]
fn warped_true2monic_coefs(coefs: &mut [f32], lambda: f32, limit: f32, order: i32) {
    let mut _i: i32;
    let mut iter: i32;
    let mut ind: i32 = 0;
    let mut tmp: f32;
    let mut maxabs: f32;
    let mut chirp: f32;
    let mut gain: f32;
    _i = order - 1;
    while _i > 0 {
        coefs[(_i - 1) as usize] -= lambda * coefs[_i as usize];
        _i -= 1;
    }
    gain = (1.0f32 - lambda * lambda) / (1.0f32 + lambda * coefs[0]);
    _i = 0;
    while _i < order {
        coefs[_i as usize] *= gain;
        _i += 1;
    }
    iter = 0;
    while iter < 10 {
        maxabs = -1.0f32;
        _i = 0;
        while _i < order {
            tmp = coefs[_i as usize].abs();
            if tmp > maxabs {
                maxabs = tmp;
                ind = _i;
            }
            _i += 1;
        }
        if maxabs <= limit {
            return;
        }
        _i = 1;
        while _i < order {
            coefs[(_i - 1) as usize] += lambda * coefs[_i as usize];
            _i += 1;
        }
        gain = 1.0f32 / gain;
        _i = 0;
        while _i < order {
            coefs[_i as usize] *= gain;
            _i += 1;
        }
        chirp = 0.99f32
            - (0.8f32 + 0.1f32 * iter as f32) * (maxabs - limit) / (maxabs * (ind + 1) as f32);
        bwexpander(coefs, order, chirp);
        _i = order - 1;
        while _i > 0 {
            coefs[(_i - 1) as usize] -= lambda * coefs[_i as usize];
            _i -= 1;
        }
        gain = (1.0f32 - lambda * lambda) / (1.0f32 + lambda * coefs[0]);
        _i = 0;
        while _i < order {
            coefs[_i as usize] *= gain;
            _i += 1;
        }
        iter += 1;
    }
}

/// Upstream C: silk/float/noise_shape_analysis_FLP.c:limit_coefs
#[inline]
fn limit_coefs(coefs: &mut [f32], limit: f32, order: i32) {
    let mut _i: i32;
    let mut iter: i32;
    let mut ind: i32 = 0;
    let mut tmp: f32;
    let mut maxabs: f32;
    let mut chirp: f32;
    iter = 0;
    while iter < 10 {
        maxabs = -1.0f32;
        _i = 0;
        while _i < order {
            tmp = coefs[_i as usize].abs();
            if tmp > maxabs {
                maxabs = tmp;
                ind = _i;
            }
            _i += 1;
        }
        if maxabs <= limit {
            return;
        }
        chirp = 0.99f32
            - (0.8f32 + 0.1f32 * iter as f32) * (maxabs - limit) / (maxabs * (ind + 1) as f32);
        bwexpander(coefs, order, chirp);
        iter += 1;
    }
}

impl EncoderState {
    /// Upstream C: silk/float/noise_shape_analysis_FLP.c:silk_noise_shape_analysis_FLP
    pub(crate) fn analyze_noise_shape(
        &mut self,
        ps_enc_ctrl: &mut EncoderFrameParams,
        pitch_res: &[f32],
        x: &[f32],
    ) {
        let ps_shape_st: &mut ShapeState = &mut self.shape;
        let mut k: i32;
        let n_samples: i32;
        let n_segs: i32;
        let mut snr_adj_db: f32;
        let mut harm_shape_gain: f32;

        let mut nrg: f32;
        let mut log_energy: f32;
        let mut log_energy_prev: f32;
        let mut energy_variation: f32;

        let mut strength: f32;
        let mut b: f32;

        let mut x_windowed = [[0.0; SHAPE_LPC_WIN_MAX]; 2];
        let mut auto_corr = [[0.0; MAX_SHAPE_LPC_ORDER as usize + 1]; MAX_NB_SUBFR];
        let mut rc: [f32; 25] = [0.; 25];
        let mut x_off: usize = 0;
        let mut pitch_res_off: usize = 0;

        // x starts at -la_shape offset relative to frame data
        snr_adj_db = self.common.snr_db_q7 as f32 * (1_f32 / 128.0f32);
        ps_enc_ctrl.input_quality = 0.5f32
            * (self.common.input_quality_bands_q15[0_usize]
                + self.common.input_quality_bands_q15[1_usize]) as f32
            * (1.0f32 / 32768.0f32);
        ps_enc_ctrl.coding_quality = sigmoid(0.25f32 * (snr_adj_db - 20.0f32));
        if self.common.use_cbr == 0 {
            b = 1.0f32 - self.common.speech_activity_q8 as f32 * (1.0f32 / 256.0f32);
            snr_adj_db -= BG_SNR_DECR_DB
                * ps_enc_ctrl.coding_quality
                * (0.5f32 + 0.5f32 * ps_enc_ctrl.input_quality)
                * b
                * b;
        }
        if self.common.indices.signal_type == SignalType::Voiced {
            snr_adj_db += HARM_SNR_INCR_DB * self.ltp_corr;
        } else {
            snr_adj_db += (-0.4f32 * self.common.snr_db_q7 as f32 * (1_f32 / 128.0f32) + 6.0f32)
                * (1.0f32 - ps_enc_ctrl.input_quality);
        }
        if self.common.indices.signal_type == SignalType::Voiced {
            self.common.indices.quant_offset_type = QuantOffsetType::Low;
        } else {
            n_samples = 2 * self.common.fs_khz;
            energy_variation = 0.0f32;
            log_energy_prev = 0.0f32;
            n_segs = 5 * i32::from(self.common.nb_subfr as i16) / 2;
            k = 0;
            while k < n_segs {
                nrg = n_samples as f32
                    + vector_energy(&pitch_res[pitch_res_off..pitch_res_off + n_samples as usize])
                        as f32;
                log_energy = log2(f64::from(nrg));
                if k > 0 {
                    energy_variation += (log_energy - log_energy_prev).abs();
                }
                log_energy_prev = log_energy;
                pitch_res_off += n_samples as usize;
                k += 1;
            }
            if energy_variation > ENERGY_VARIATION_THRESHOLD_QNT_OFFSET * (n_segs - 1) as f32 {
                self.common.indices.quant_offset_type = QuantOffsetType::Low;
            } else {
                self.common.indices.quant_offset_type = QuantOffsetType::High;
            }
        }
        strength = FIND_PITCH_WHITE_NOISE_FRACTION * ps_enc_ctrl.pred_gain;
        let bwexp: f32 = BANDWIDTH_EXPANSION / (1.0f32 + strength * strength);
        let warping: f32 =
            self.common.warping_q16 as f32 / 65536.0f32 + 0.01f32 * ps_enc_ctrl.coding_quality;
        let length = self.common.shape_win_length as usize;
        let order = self.common.shaping_lpc_order as usize;
        // All subframes have the same window.
        let flat_part = self.common.fs_khz as usize * 3;
        let slope_part = (length - flat_part) / 2;
        let rising = SineSlope::new(Slope::Rising, slope_part);
        let falling = SineSlope::new(Slope::Falling, slope_part);
        let auto_corr = &mut auto_corr[..self.common.nb_subfr];
        // A frame has two or four subframes.
        for auto_corr in auto_corr.as_chunks_mut::<2>().0 {
            for x_windowed in &mut x_windowed {
                let x = &x[x_off..x_off + length];
                rising.apply(&mut x_windowed[..slope_part], &x[..slope_part]);
                x_windowed[slope_part..length - slope_part]
                    .copy_from_slice(&x[slope_part..length - slope_part]);
                falling.apply(
                    &mut x_windowed[length - slope_part..length],
                    &x[length - slope_part..],
                );
                x_off += self.common.subfr_length;
            }
            if self.common.warping_q16 > 0 {
                warped_autocorrelation(auto_corr, &x_windowed, warping, length, order);
            } else {
                for (auto_corr, x_windowed) in auto_corr.iter_mut().zip(&x_windowed) {
                    autocorrelation(
                        &mut auto_corr[..=order],
                        &x_windowed[..length],
                        self.common.arch,
                    );
                }
            }
        }
        k = 0;
        for auto_corr in auto_corr {
            auto_corr[0_usize] += auto_corr[0_usize] * SHAPE_WHITE_NOISE_FRACTION + 1.0f32;
            nrg = schur(&mut rc, auto_corr, self.common.shaping_lpc_order);
            k2a(
                &mut (&mut ps_enc_ctrl.ar)[(k * MAX_SHAPE_LPC_ORDER) as usize..],
                &rc,
                self.common.shaping_lpc_order,
            );
            ps_enc_ctrl.gains[k as usize] = sqrt(nrg);
            if self.common.warping_q16 > 0 {
                ps_enc_ctrl.gains[k as usize] *= warped_gain(
                    &(&ps_enc_ctrl.ar)[(k * MAX_SHAPE_LPC_ORDER) as usize..],
                    warping,
                    self.common.shaping_lpc_order,
                );
            }
            bwexpander(
                &mut (&mut ps_enc_ctrl.ar)[(k * MAX_SHAPE_LPC_ORDER) as usize..],
                self.common.shaping_lpc_order,
                bwexp,
            );
            if self.common.warping_q16 > 0 {
                warped_true2monic_coefs(
                    &mut (&mut ps_enc_ctrl.ar)[(k * MAX_SHAPE_LPC_ORDER) as usize..],
                    warping,
                    3.999f32,
                    self.common.shaping_lpc_order,
                );
            } else {
                limit_coefs(
                    &mut (&mut ps_enc_ctrl.ar)[(k * MAX_SHAPE_LPC_ORDER) as usize..],
                    3.999f32,
                    self.common.shaping_lpc_order,
                );
            }
            k += 1;
        }
        let gain_mult: f32 = exp2(-0.16f32 * snr_adj_db);
        let gain_add: f32 = exp2(0.16f32 * MIN_QGAIN_DB as f32);
        k = 0;
        while k < self.common.nb_subfr as i32 {
            ps_enc_ctrl.gains[k as usize] *= gain_mult;
            ps_enc_ctrl.gains[k as usize] += gain_add;
            k += 1;
        }
        strength = LOW_FREQ_SHAPING
            * (1.0f32
                + LOW_QUALITY_LOW_FREQ_SHAPING_DECR
                    * (self.common.input_quality_bands_q15[0_usize] as f32
                        * (1.0f32 / 32768.0f32)
                        - 1.0f32));
        strength *= self.common.speech_activity_q8 as f32 * (1.0f32 / 256.0f32);
        let tilt: f32 = if self.common.indices.signal_type == SignalType::Voiced {
            k = 0;
            while k < self.common.nb_subfr as i32 {
                b = 0.2f32 / self.common.fs_khz as f32
                    + 3.0f32 / ps_enc_ctrl.pitch_l[k as usize] as f32;
                ps_enc_ctrl.lf_ma_shp[k as usize] = -1.0f32 + b;
                ps_enc_ctrl.lf_ar_shp[k as usize] = 1.0f32 - b - b * strength;
                k += 1;
            }
            -HP_NOISE_COEF
                - (1_f32 - HP_NOISE_COEF)
                    * HARM_HP_NOISE_COEF
                    * self.common.speech_activity_q8 as f32
                    * (1.0f32 / 256.0f32)
        } else {
            b = 1.3f32 / self.common.fs_khz as f32;
            ps_enc_ctrl.lf_ma_shp[0_usize] = -1.0f32 + b;
            ps_enc_ctrl.lf_ar_shp[0_usize] = 1.0f32 - b - b * strength * 0.6f32;
            k = 1;
            while k < self.common.nb_subfr as i32 {
                ps_enc_ctrl.lf_ma_shp[k as usize] = ps_enc_ctrl.lf_ma_shp[0_usize];
                ps_enc_ctrl.lf_ar_shp[k as usize] = ps_enc_ctrl.lf_ar_shp[0_usize];
                k += 1;
            }
            -HP_NOISE_COEF
        };
        if USE_HARM_SHAPING != 0 && self.common.indices.signal_type == SignalType::Voiced {
            harm_shape_gain = HARMONIC_SHAPING;
            harm_shape_gain += HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING
                * (1.0f32 - (1.0f32 - ps_enc_ctrl.coding_quality) * ps_enc_ctrl.input_quality);
            harm_shape_gain *= sqrt(self.ltp_corr);
        } else {
            harm_shape_gain = 0.0f32;
        }
        k = 0;
        while k < self.common.nb_subfr as i32 {
            ps_shape_st.harm_shape_gain_smth +=
                SUBFR_SMTH_COEF * (harm_shape_gain - ps_shape_st.harm_shape_gain_smth);
            ps_enc_ctrl.harm_shape_gain[k as usize] = ps_shape_st.harm_shape_gain_smth;
            ps_shape_st.tilt_smth += SUBFR_SMTH_COEF * (tilt - ps_shape_st.tilt_smth);
            ps_enc_ctrl.tilt[k as usize] = ps_shape_st.tilt_smth;
            k += 1;
        }
    }
}

/// A value for each of two windows.
#[derive(Clone, Copy, Debug, Default)]
struct Pair([f64; 2]);

impl Add for Pair {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        Self([self.0[0] + other.0[0], self.0[1] + other.0[1]])
    }
}

impl Sub for Pair {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        Self([self.0[0] - other.0[0], self.0[1] - other.0[1]])
    }
}

impl Mul for Pair {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        Self([self.0[0] * other.0[0], self.0[1] * other.0[1]])
    }
}

/// Computes the first `order + 1` autocorrelations of two windows.
///
/// Upstream C: silk/float/warped_autocorrelation_FLP.c:silk_warped_autocorrelation_FLP
pub fn warped_autocorrelation(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER as usize + 1]; 2],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]; 2],
    warping: f32,
    length: usize,
    order: usize,
) {
    // Zeros fill up the last pass, and add nothing to the sums.
    let samples: [_; SHAPE_LPC_WIN_MAX] = array::from_fn(|n| {
        Pair(array::from_fn(|k| {
            if n < length {
                f64::from(windows[k][n])
            } else {
                0.0
            }
        }))
    });
    let (samples, _) = samples.as_chunks::<SAMPLES_PER_PASS>();

    let warping = Pair([f64::from(warping); 2]);
    let mut last_input = Pair::default();
    let mut energy = Pair::default();
    let mut state = [Pair::default(); MAX_SHAPE_LPC_ORDER as usize];
    let mut sums = [Pair::default(); MAX_SHAPE_LPC_ORDER as usize];
    for samples in &samples[..length.div_ceil(SAMPLES_PER_PASS)] {
        for &sample in samples {
            energy = energy + sample * sample;
        }
        // Each section filters the outputs of the section before it for all samples of the pass.
        let mut outputs = *samples;
        let mut warped = samples.map(|sample| warping * sample);
        let mut last = mem::replace(&mut last_input, samples[SAMPLES_PER_PASS - 1]);
        for (state, sum) in state[..order].iter_mut().zip(&mut sums[..order]) {
            let mut input = last;
            last = *state;
            let mut warped_output = warping * last;
            for ((output, warped), &sample) in outputs.iter_mut().zip(&mut warped).zip(samples) {
                let next = input + warped_output - *warped;
                *sum = *sum + sample * next;
                input = mem::replace(output, next);
                warped_output = warping * next;
                *warped = warped_output;
            }
            *state = outputs[SAMPLES_PER_PASS - 1];
        }
    }

    for (i, corr) in corr.iter_mut().enumerate() {
        corr[0] = energy.0[i] as f32;
        for (corr, sum) in corr[1..=order].iter_mut().zip(&sums) {
            *corr = sum.0[i] as f32;
        }
    }
}

/// Direction of a sine window.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Slope {
    /// From 0 to 1.
    Rising,
    /// From 1 to 0.
    Falling,
}

/// Half of a sine window, for any number of signals.
#[derive(derive_more::Debug)]
struct SineSlope {
    /// Each sample is multiplied by one of these first.
    #[debug(skip)]
    scales: [f32; MAX_LENGTH],
    #[debug(skip)]
    sines: [f32; MAX_LENGTH],
    length: usize,
}

impl SineSlope {
    /// Computes a slope of `length` samples.
    #[must_use]
    pub(super) fn new(slope: Slope, length: usize) -> Self {
        debug_assert!(length & 3 == 0);
        let freq: f32 = PI / (length + 1) as f32;
        let c: f32 = 2.0f32 - freq * freq;
        let (mut s0, mut s1) = if slope == Slope::Rising {
            (0.0f32, freq)
        } else {
            (1.0f32, 0.5f32 * c)
        };
        let mut sines = [0.0; MAX_LENGTH];
        for sines in sines[..length].chunks_exact_mut(4) {
            sines[0] = s0 + s1;
            sines[1] = s1;
            s0 = c * s1 - s0;
            sines[2] = s1 + s0;
            sines[3] = s0;
            s1 = c * s0 - s1;
        }
        // Every other sine is a sum of two.
        let scales = array::from_fn(|k| if k % 2 == 0 { 0.5 } else { 1.0 });
        Self {
            scales,
            sines,
            length,
        }
    }

    /// Writes the windowed `px` to `px_win`.
    pub(super) fn apply(&self, px_win: &mut [f32], px: &[f32]) {
        let weights = iter::zip(&self.scales[..self.length], &self.sines[..self.length]);
        for ((px_win, &px), (&scale, &sine)) in px_win.iter_mut().zip(px).zip(weights) {
            *px_win = px * scale * sine;
        }
    }
}

/// Upstream C: silk/float/apply_sine_window_FLP.c:silk_apply_sine_window_FLP
pub(crate) fn apply_sine_window(px_win: &mut [f32], px: &[f32], slope: Slope, length: i32) {
    SineSlope::new(slope, length as usize).apply(px_win, px);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn autocorrelate_by_sample(window: &[f32], warping: f32, order: usize) -> Vec<f32> {
        let warping = f64::from(warping);
        let mut state = vec![0.0; order + 1];
        let mut corr = vec![0.0; order + 1];
        for &sample in window {
            let mut output = f64::from(sample);
            for i in 0..=order {
                let input = mem::replace(&mut state[i], output);
                corr[i] += state[0] * output;
                if i < order {
                    output = input + warping * state[i + 1] - warping * output;
                }
            }
        }
        corr.into_iter().map(|corr| corr as f32).collect()
    }

    #[test]
    fn sums_are_added_in_sample_order() {
        let mut seed = 1u32;
        let windows = [(); 2].map(|()| {
            [(); SHAPE_LPC_WIN_MAX].map(|()| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 >> 8) as f32 / 256.0
            })
        });
        for order in (12..=MAX_SHAPE_LPC_ORDER as usize).step_by(2) {
            for length in [88, 120, 180, 239, SHAPE_LPC_WIN_MAX] {
                let mut corr = [[0.0; MAX_SHAPE_LPC_ORDER as usize + 1]; 2];
                warped_autocorrelation(&mut corr, &windows, 0.2438, length, order);
                for (corr, window) in corr.iter().zip(&windows) {
                    let expected = autocorrelate_by_sample(&window[..length], 0.2438, order);
                    assert_eq!(corr[..=order], expected, "{order}, {length}");
                }
            }
        }
    }
}
