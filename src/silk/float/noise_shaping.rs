//! Noise shaping analysis.
// Upstream C: `silk/float/noise_shape_analysis_FLP.c`
// Upstream C: `silk/float/warped_autocorrelation_FLP.c`
// Upstream C: `silk/float/apply_sine_window_FLP.c`

use core::{
    array,
    f32::consts::PI,
    iter,
    ops::{Add, Mul, Range, Sub},
};

#[cfg(not(feature = "simd"))]
use crate::arch::Arch;
#[cfg(feature = "simd")]
pub use crate::silk::simd::warped_autocorrelation;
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
// More samples make more operations independent of each other, but the values of a step have to fit
// into the registers. These numbers were the fastest ones. For the last case only wasm32 was timed.
const SAMPLES_PER_PASS: usize = if cfg!(any(target_arch = "aarch64", target_feature = "simd128")) {
    5
} else if cfg!(target_arch = "x86_64") {
    4
} else if cfg!(target_arch = "x86") {
    2
} else {
    3
};

/// The longest slope of a window, 6 ms at 16 kHz.
const MAX_LENGTH: usize = 96;

/// Computes the gain for a zero mean log frequency response on a non-warped frequency scale.
///
/// With it, the warped filter can be implemented with a minimum-phase monic
/// filter. A monic filter is one with the first coefficient equal to 1.0. In
/// SILK we omit the first coefficient in an array of coefficients, for monic
/// filters.
// Upstream C: silk/float/noise_shape_analysis_FLP.c:warped_gain
#[inline]
#[must_use]
fn warped_gain(coefs: &[f32], mut lambda: f32, order: usize) -> f32 {
    let mut gain: f32;
    lambda = -lambda;
    gain = coefs[order - 1];
    for &coef in coefs[..order - 1].iter().rev() {
        gain = lambda * gain + coef;
    }
    1.0f32 / (1.0f32 - lambda * gain)
}

/// Converts warped filter coefficients to monic pseudo-warped coefficients.
///
/// This limits the maximum amplitude of the monic coefficients to `limit`, by
/// using bandwidth expansion on the true coefficients. The result of the last
/// of 10 steps is not checked.
// Upstream C: silk/float/noise_shape_analysis_FLP.c:warped_true2monic_coefs
#[inline]
fn warped_true2monic_coefs(coefs: &mut [f32], lambda: f32, limit: f32, order: usize) {
    let mut ind = 0;
    let mut tmp: f32;
    let mut maxabs: f32;
    let mut chirp: f32;
    let mut gain: f32;
    // A load overlapping the last store waits for it, so the loops carry the value in a local.
    let mut carried = coefs[order - 1];
    for coef in coefs[..order - 1].iter_mut().rev() {
        *coef -= lambda * carried;
        carried = *coef;
    }
    gain = (1.0f32 - lambda * lambda) / (1.0f32 + lambda * coefs[0]);
    for _i in 0..order {
        coefs[_i] *= gain;
    }
    for iter in 0..10 {
        maxabs = -1.0f32;
        for _i in 0..order {
            tmp = coefs[_i].abs();
            if tmp > maxabs {
                maxabs = tmp;
                ind = _i;
            }
        }
        if maxabs <= limit {
            return;
        }
        for _i in 1..order {
            coefs[_i - 1] += lambda * coefs[_i];
        }
        gain = 1.0f32 / gain;
        for _i in 0..order {
            coefs[_i] *= gain;
        }
        chirp = 0.99f32
            - (0.8f32 + 0.1f32 * iter as f32) * (maxabs - limit) / (maxabs * (ind + 1) as f32);
        bwexpander(coefs, order, chirp);
        let mut carried = coefs[order - 1];
        for coef in coefs[..order - 1].iter_mut().rev() {
            *coef -= lambda * carried;
            carried = *coef;
        }
        gain = (1.0f32 - lambda * lambda) / (1.0f32 + lambda * coefs[0]);
        for _i in 0..order {
            coefs[_i] *= gain;
        }
    }
}

// Upstream C: silk/float/noise_shape_analysis_FLP.c:limit_coefs
#[inline]
fn limit_coefs(coefs: &mut [f32], limit: f32, order: usize) {
    let mut ind = 0;
    let mut tmp: f32;
    let mut maxabs: f32;
    let mut chirp: f32;
    for iter in 0..10 {
        maxabs = -1.0f32;
        for _i in 0..order {
            tmp = coefs[_i].abs();
            if tmp > maxabs {
                maxabs = tmp;
                ind = _i;
            }
        }
        if maxabs <= limit {
            return;
        }
        chirp = 0.99f32
            - (0.8f32 + 0.1f32 * iter as f32) * (maxabs - limit) / (maxabs * (ind + 1) as f32);
        bwexpander(coefs, order, chirp);
    }
}

impl EncoderState {
    /// Computes noise shaping coefficients and initial gain values.
    ///
    /// `pitch_res` is the LPC residual of the frame from the pitch analysis.
    /// `x` holds the frame with `la_shape` more samples on each side.
    // Upstream C: silk/float/noise_shape_analysis_FLP.c:silk_noise_shape_analysis_FLP
    pub fn analyze_noise_shape(
        &mut self,
        ps_enc_ctrl: &mut EncoderFrameParams,
        pitch_res: &[f32],
        x: &[f32],
    ) {
        let ps_shape_st: &mut ShapeState = &mut self.shape;
        let n_samples: usize;
        let n_segs: usize;
        let mut snr_adj_db: f32;
        let mut harm_shape_gain: f32;

        let mut nrg: f32;
        let mut log_energy: f32;
        let mut log_energy_prev: f32;
        let mut energy_variation: f32;

        let mut strength: f32;
        let mut b: f32;

        let mut x_windowed = [[0.0; SHAPE_LPC_WIN_MAX]; MAX_NB_SUBFR];
        let mut auto_corr = [[0.0; MAX_SHAPE_LPC_ORDER + 1]; MAX_NB_SUBFR];
        let mut rc: [f32; 25] = [0.; 25];
        let mut x_off: usize = 0;
        let mut pitch_res_off: usize = 0;

        snr_adj_db = self.common.snr_db_q7 as f32 * (1_f32 / 128.0f32);
        ps_enc_ctrl.input_quality = 0.5f32
            * (self.common.input_quality_bands_q15[0_usize]
                + self.common.input_quality_bands_q15[1_usize]) as f32
            * (1.0f32 / 32768.0f32);
        ps_enc_ctrl.coding_quality = sigmoid(0.25f32 * (snr_adj_db - 20.0f32));
        if !self.common.use_cbr {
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
            // The noisier the input, the less the SNR follows its target. At 15 dB this adds 0.
            snr_adj_db += (-0.4f32 * self.common.snr_db_q7 as f32 * (1_f32 / 128.0f32) + 6.0f32)
                * (1.0f32 - ps_enc_ctrl.input_quality);
        }
        if self.common.indices.signal_type == SignalType::Voiced {
            // `process_gains` makes the final choice.
            self.common.indices.quant_offset_type = QuantOffsetType::Low;
        } else {
            // The energy of a sparse residual varies between segments of 2 ms.
            n_samples = 2 * self.common.fs_khz;
            energy_variation = 0.0f32;
            log_energy_prev = 0.0f32;
            n_segs = 5 * self.common.nb_subfr / 2;
            for k in 0..n_segs {
                nrg = n_samples as f32
                    + vector_energy(&pitch_res[pitch_res_off..pitch_res_off + n_samples]) as f32;
                log_energy = log2(f64::from(nrg));
                if k > 0 {
                    energy_variation += (log_energy - log_energy_prev).abs();
                }
                log_energy_prev = log_energy;
                pitch_res_off += n_samples;
            }
            if energy_variation > ENERGY_VARIATION_THRESHOLD_QNT_OFFSET * (n_segs - 1) as f32 {
                self.common.indices.quant_offset_type = QuantOffsetType::Low;
            } else {
                self.common.indices.quant_offset_type = QuantOffsetType::High;
            }
        }
        // The pitch analysis adds the same fraction of white noise, so `strength` is at most
        // about 1.
        strength = FIND_PITCH_WHITE_NOISE_FRACTION * ps_enc_ctrl.pred_gain;
        let bwexp: f32 = BANDWIDTH_EXPANSION / (1.0f32 + strength * strength);
        // This warps slightly more than the quantizer, to move the noise up in frequency and mask
        // it better.
        let warping: f32 =
            self.common.warping_q16 as f32 / 65536.0f32 + 0.01f32 * ps_enc_ctrl.coding_quality;
        let length = self.common.shape_win_length;
        let order = self.common.shaping_lpc_order;
        // All subframes have the same window.
        let flat_part = self.common.fs_khz * 3;
        let slope_part = (length - flat_part) / 2;
        let rising = SineSlope::new(Slope::Rising, slope_part);
        let falling = SineSlope::new(Slope::Falling, slope_part);
        let auto_corr = &mut auto_corr[..self.common.nb_subfr];
        let x_windowed = &mut x_windowed[..self.common.nb_subfr];
        for x_windowed in &mut *x_windowed {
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
            warped_autocorrelation(
                auto_corr,
                x_windowed,
                warping,
                length,
                order,
                self.common.arch,
            );
        } else {
            for (auto_corr, x_windowed) in auto_corr.iter_mut().zip(&*x_windowed) {
                autocorrelation(
                    &mut auto_corr[..=order],
                    &x_windowed[..length],
                    self.common.arch,
                );
            }
        }
        for (k, auto_corr) in auto_corr.iter_mut().enumerate() {
            auto_corr[0_usize] += auto_corr[0_usize] * SHAPE_WHITE_NOISE_FRACTION + 1.0f32;
            nrg = schur(&mut rc, auto_corr, self.common.shaping_lpc_order);
            k2a(
                &mut (&mut ps_enc_ctrl.ar)[k * MAX_SHAPE_LPC_ORDER..],
                &rc,
                self.common.shaping_lpc_order,
            );
            ps_enc_ctrl.gains[k] = sqrt(nrg);
            if self.common.warping_q16 > 0 {
                ps_enc_ctrl.gains[k] *= warped_gain(
                    &(&ps_enc_ctrl.ar)[k * MAX_SHAPE_LPC_ORDER..],
                    warping,
                    self.common.shaping_lpc_order,
                );
            }
            bwexpander(
                &mut (&mut ps_enc_ctrl.ar)[k * MAX_SHAPE_LPC_ORDER..],
                self.common.shaping_lpc_order,
                bwexp,
            );
            if self.common.warping_q16 > 0 {
                warped_true2monic_coefs(
                    &mut (&mut ps_enc_ctrl.ar)[k * MAX_SHAPE_LPC_ORDER..],
                    warping,
                    3.999f32,
                    self.common.shaping_lpc_order,
                );
            } else {
                limit_coefs(
                    &mut (&mut ps_enc_ctrl.ar)[k * MAX_SHAPE_LPC_ORDER..],
                    3.999f32,
                    self.common.shaping_lpc_order,
                );
            }
        }
        let gain_mult: f32 = exp2(-0.16f32 * snr_adj_db);
        let gain_add: f32 = exp2(0.16f32 * MIN_QGAIN_DB as f32);
        for k in 0..self.common.nb_subfr {
            ps_enc_ctrl.gains[k] *= gain_mult;
            ps_enc_ctrl.gains[k] += gain_add;
        }
        strength = LOW_FREQ_SHAPING
            * (1.0f32
                + LOW_QUALITY_LOW_FREQ_SHAPING_DECR
                    * (self.common.input_quality_bands_q15[0_usize] as f32
                        * (1.0f32 / 32768.0f32)
                        - 1.0f32));
        strength *= self.common.speech_activity_q8 as f32 * (1.0f32 / 256.0f32);
        let tilt: f32 = if self.common.indices.signal_type == SignalType::Voiced {
            for k in 0..self.common.nb_subfr {
                b = 0.2f32 / self.common.fs_khz as f32 + 3.0f32 / ps_enc_ctrl.pitch_l[k] as f32;
                ps_enc_ctrl.lf_ma_shp[k] = -1.0f32 + b;
                ps_enc_ctrl.lf_ar_shp[k] = 1.0f32 - b - b * strength;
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
            for k in 1..self.common.nb_subfr {
                ps_enc_ctrl.lf_ma_shp[k] = ps_enc_ctrl.lf_ma_shp[0_usize];
                ps_enc_ctrl.lf_ar_shp[k] = ps_enc_ctrl.lf_ar_shp[0_usize];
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
        for k in 0..self.common.nb_subfr {
            ps_shape_st.harm_shape_gain_smth +=
                SUBFR_SMTH_COEF * (harm_shape_gain - ps_shape_st.harm_shape_gain_smth);
            ps_enc_ctrl.harm_shape_gain[k] = ps_shape_st.harm_shape_gain_smth;
            ps_shape_st.tilt_smth += SUBFR_SMTH_COEF * (tilt - ps_shape_st.tilt_smth);
            ps_enc_ctrl.tilt[k] = ps_shape_st.tilt_smth;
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

/// What an allpass section passes on from one sample to the next.
#[derive(Clone, Copy, Debug, Default)]
struct Section {
    /// The last input plus the warped last output.
    input: Pair,
    /// The autocorrelation up to the last sample.
    sum: Pair,
}

/// A pass of samples over the allpass sections, each sample one section behind the one before it.
#[derive(Debug)]
struct Pass {
    warping: Pair,
    /// The output of the last section, for each sample.
    outputs: [Pair; SAMPLES_PER_PASS],
    /// `outputs` times `warping`.
    warped: [Pair; SAMPLES_PER_PASS],
    /// The next section of each sample. The first sample takes it from the last pass.
    sections: [Section; SAMPLES_PER_PASS],
}

impl Pass {
    #[inline]
    fn new(samples: &[Pair; SAMPLES_PER_PASS], warping: Pair) -> Self {
        Self {
            warping,
            outputs: *samples,
            warped: samples.map(|sample| warping * sample),
            sections: Default::default(),
        }
    }

    /// Filters each sample `n` of `range` with section `step - n`.
    #[inline(always)]
    fn step(
        &mut self,
        samples: &[Pair; SAMPLES_PER_PASS],
        sections: &mut [Section; MAX_SHAPE_LPC_ORDER],
        step: usize,
        range: Range<usize>,
    ) {
        for n in range.rev() {
            let section = if n == 0 {
                sections[step]
            } else {
                self.sections[n]
            };
            // The result would round differently with `warping` factored out.
            let output = section.input - self.warped[n];
            self.warped[n] = self.warping * output;
            let section = Section {
                input: self.outputs[n] + self.warped[n],
                sum: section.sum + samples[n] * output,
            };
            self.outputs[n] = output;
            if n + 1 < SAMPLES_PER_PASS {
                self.sections[n + 1] = section;
            } else {
                sections[step - n] = section;
            }
        }
    }
}

/// Computes the autocorrelations of two or four windows, in a build without SIMD.
// Upstream C: silk/float/main_FLP.h:silk_warped_autocorrelation_FLP
#[cfg(not(feature = "simd"))]
pub fn warped_autocorrelation(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER + 1]],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]],
    warping: f32,
    length: usize,
    order: usize,
    _arch: Arch,
) {
    for (corr, windows) in iter::zip(corr.as_chunks_mut::<2>().0, windows.as_chunks::<2>().0) {
        warped_autocorrelation_scalar(corr, windows, warping, length, order);
    }
}

/// Computes the autocorrelations of two windows for a warped frequency axis.
///
/// `corr` receives the lags 0 to `order`, and `warping` is the warping
/// coefficient.
// Upstream C: silk/float/warped_autocorrelation_FLP.c:silk_warped_autocorrelation_FLP
pub(crate) fn warped_autocorrelation_scalar(
    corr: &mut [[f32; MAX_SHAPE_LPC_ORDER + 1]; 2],
    windows: &[[f32; SHAPE_LPC_WIN_MAX]; 2],
    warping: f32,
    length: usize,
    order: usize,
) {
    // LLVM computes both windows with the same instructions only without bounds checks in the loop.
    // These limits remove them, and more sections than `order` change nothing.
    let last_step = order.clamp(SAMPLES_PER_PASS, MAX_SHAPE_LPC_ORDER);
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
    let mut energy = Pair::default();
    let mut sections = [Section::default(); MAX_SHAPE_LPC_ORDER];
    for samples in &samples[..length.div_ceil(SAMPLES_PER_PASS)] {
        for &sample in samples {
            energy = energy + sample * sample;
        }
        let mut pass = Pass::new(samples, warping);
        for step in 0..SAMPLES_PER_PASS - 1 {
            pass.step(samples, &mut sections, step, 0..step + 1);
        }
        for step in SAMPLES_PER_PASS - 1..last_step {
            pass.step(samples, &mut sections, step, 0..SAMPLES_PER_PASS);
        }
        for n in 1..SAMPLES_PER_PASS {
            pass.step(
                samples,
                &mut sections,
                last_step + n - 1,
                n..SAMPLES_PER_PASS,
            );
        }
    }

    for (i, corr) in corr.iter_mut().enumerate() {
        corr[0] = energy.0[i] as f32;
        for (corr, section) in corr[1..=order].iter_mut().zip(&sections) {
            *corr = section.sum.0[i] as f32;
        }
    }
}

/// Direction of a sine window.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Slope {
    /// From 0 to pi/2, rising from 0 to 1.
    Rising,
    /// From pi/2 to pi, falling from 1 to 0.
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
    /// Computes a slope of `length` samples, a multiple of 4.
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
        // sin(n * f) = 2 * cos(f) * sin((n - 1) * f) - sin((n - 2) * f), and `c` is close to
        // 2 * cos(f).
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

    /// Applies the sine window to the signal `px`, and writes the result to `px_win`.
    pub(super) fn apply(&self, px_win: &mut [f32], px: &[f32]) {
        let weights = iter::zip(&self.scales[..self.length], &self.sines[..self.length]);
        for ((px_win, &px), (&scale, &sine)) in px_win.iter_mut().zip(px).zip(weights) {
            *px_win = px * scale * sine;
        }
    }
}

// Upstream C: silk/float/apply_sine_window_FLP.c:silk_apply_sine_window_FLP
pub(crate) fn apply_sine_window(px_win: &mut [f32], px: &[f32], slope: Slope, length: usize) {
    SineSlope::new(slope, length).apply(px_win, px);
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};
    use core::mem;

    use super::*;
    use crate::arch::{Arch, select_arch};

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
        let mut windows = [(); 4].map(|()| {
            [(); SHAPE_LPC_WIN_MAX].map(|()| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 >> 8) as f32 / 256.0
            })
        });
        // The energy is halfway between two `f32` values, and the last two samples count only if
        // they are added first.
        windows[1] = [0.0; SHAPE_LPC_WIN_MAX];
        windows[1][..4].copy_from_slice(&[1.0, 2.0f32.powi(-12), 9.4e-9, 9.4e-9]);
        for order in (12..=MAX_SHAPE_LPC_ORDER).step_by(2) {
            for length in [88, 120, 180, 239, SHAPE_LPC_WIN_MAX] {
                let expected =
                    windows.map(|window| autocorrelate_by_sample(&window[..length], 0.2438, order));
                for arch in [Arch::Scalar, select_arch()] {
                    let mut corr = [[0.0; MAX_SHAPE_LPC_ORDER + 1]; 4];
                    warped_autocorrelation(&mut corr, &windows, 0.2438, length, order, arch);
                    for (corr, expected) in corr.iter().zip(&expected) {
                        assert_eq!(corr[..=order], *expected, "{arch:?}, {order}, {length}");
                    }
                }
            }
        }
    }
}
