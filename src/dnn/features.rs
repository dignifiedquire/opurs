//! Extraction of the features that deep PLC and DRED use, from PCM audio.
//!
//! Upstream C: `dnn/lpcnet_enc.c`, `dnn/lpcnet_private.h`

use alloc::{vec, vec::Vec};

use num_complex::Complex32;

#[cfg(all(feature = "builtin-weights", feature = "dred"))]
use crate::dnn::pitchdnn::PitchDnn;
#[cfg(feature = "dred")]
use crate::dnn::weights::WeightArray;
use crate::{
    arch::Arch,
    celt::{
        lpc::fir,
        math::log2,
        pitch::{inner_prod, pitch_xcorr},
    },
    dnn::{
        pitchdnn::{PITCH_MAX_PERIOD, PITCH_MIN_PERIOD, PitchDnnState},
        spectrum::{
            FRAME_SIZE, FREQ_SIZE, LPC_ORDER, NB_BANDS, OVERLAP_SIZE, PREEMPHASIS, WINDOW_SIZE,
            apply_window, compute_band_energy, dct, forward_transform, lpc_from_cepstrum,
        },
    },
    float,
};

// Keep float literals aligned with upstream C constants.

pub(crate) const NB_TOTAL_FEATURES: usize = 36;

const PITCH_FRAME_SIZE: usize = 320;
const PITCH_BUF_SIZE: usize = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE;

const PITCH_IF_MAX_FREQ: usize = 30;
const PITCH_IF_FEATURES: usize = 3 * PITCH_IF_MAX_FREQ - 2;

const TRAINING_OFFSET_5MS: usize = 1;
const TRAINING_OFFSET: usize = 80 * TRAINING_OFFSET_5MS;

// --- LPCNet Encoder State ---

/// LPCNet encoder state for feature extraction.
///
/// Upstream C: dnn/lpcnet_private.h:LPCNetEncState
#[derive(Clone, derive_more::Debug)]
pub struct FeatureExtractor {
    pub pitchdnn: PitchDnnState,
    #[debug(skip)]
    pub analysis_mem: Vec<f32>,
    pub mem_preemph: f32,
    #[debug(skip)]
    prev_if: Vec<Complex32>,
    #[debug(skip)]
    if_features: Vec<f32>,
    #[debug(skip)]
    xcorr_features: Vec<f32>,
    pub dnn_pitch: f32,
    #[debug(skip)]
    pitch_mem: Vec<f32>,
    pitch_filt: f32,
    #[debug(skip)]
    exc_buf: Vec<f32>,
    #[debug(skip)]
    lp_buf: Vec<f32>,
    #[debug(skip)]
    lp_mem: [f32; 2],
    #[debug(skip)]
    pub lpc: Vec<f32>,
    #[debug(skip)]
    pub features: Vec<f32>,
}

impl FeatureExtractor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pitchdnn: PitchDnnState::new(),
            analysis_mem: vec![0.0; OVERLAP_SIZE],
            mem_preemph: 0.0,
            prev_if: vec![Complex32::default(); PITCH_IF_MAX_FREQ],
            if_features: vec![0.0; PITCH_IF_FEATURES],
            xcorr_features: vec![0.0; PITCH_MAX_PERIOD - PITCH_MIN_PERIOD],
            dnn_pitch: 0.0,
            pitch_mem: vec![0.0; LPC_ORDER],
            pitch_filt: 0.0,
            exc_buf: vec![0.0; PITCH_BUF_SIZE],
            lp_buf: vec![0.0; PITCH_BUF_SIZE],
            lp_mem: [0.0; 2],
            lpc: vec![0.0; LPC_ORDER],
            features: vec![0.0; NB_TOTAL_FEATURES],
        }
    }

    /// Clears the analysis state and keeps the PitchDNN model.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:lpcnet_encoder_reset
    pub(crate) fn reset(&mut self) {
        self.analysis_mem.fill(0.0);
        self.mem_preemph = 0.0;
        self.prev_if.fill(Complex32::ZERO);
        self.if_features.fill(0.0);
        self.xcorr_features.fill(0.0);
        self.dnn_pitch = 0.0;
        self.pitch_mem.fill(0.0);
        self.pitch_filt = 0.0;
        self.exc_buf.fill(0.0);
        self.lp_buf.fill(0.0);
        self.lp_mem = [0.0; 2];
        self.lpc.fill(0.0);
        self.features.fill(0.0);
        self.pitchdnn.reset();
    }

    /// Clears the encoder state and installs the built-in PitchDNN model.
    ///
    /// Without `builtin-weights` it keeps the loaded model. Upstream's
    /// `USE_WEIGHTS_FILE` build clears it.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:lpcnet_encoder_init
    #[cfg(feature = "dred")]
    pub fn reset_and_load_builtin(&mut self) {
        self.reset();
        #[cfg(feature = "builtin-weights")]
        if let Some(model) = PitchDnn::builtin() {
            self.pitchdnn.model = model;
        }
    }

    /// Replaces the PitchDNN model and keeps the analysis state.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:lpcnet_encoder_load_model
    #[cfg(feature = "dred")]
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        self.pitchdnn.load_model(arrays)
    }

    /// Compute spectral features from input, FFT, and band energy.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:frame_analysis
    fn analyze_frame(&mut self, x_out: &mut [Complex32], ex: &mut [f32], input: &[f32]) {
        let mut x = [0.0f32; WINDOW_SIZE];
        x[..OVERLAP_SIZE].copy_from_slice(&self.analysis_mem);
        x[OVERLAP_SIZE..OVERLAP_SIZE + FRAME_SIZE].copy_from_slice(&input[..FRAME_SIZE]);
        self.analysis_mem
            .copy_from_slice(&input[FRAME_SIZE - OVERLAP_SIZE..FRAME_SIZE]);
        apply_window(&mut x);
        forward_transform(x_out, &x);
        compute_band_energy(ex, x_out);
    }

    /// Compute full frame features from input PCM.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:compute_frame_features
    pub(crate) fn compute_frame_features(&mut self, input: &[f32], arch: Arch) {
        let mut aligned_in = [0.0f32; FRAME_SIZE];
        aligned_in[..TRAINING_OFFSET]
            .copy_from_slice(&self.analysis_mem[OVERLAP_SIZE - TRAINING_OFFSET..OVERLAP_SIZE]);

        let mut x_fft = [Complex32::ZERO; FREQ_SIZE];
        let mut ex = [0.0f32; NB_BANDS];
        self.analyze_frame(&mut x_fft, &mut ex, input);

        // Instantaneous frequency features
        self.if_features[0] = ((1.0 / 64.0)
            * (10.0 * log10_approx(1e-15 + x_fft[0].re * x_fft[0].re) - 6.0))
            .clamp(-1.0, 1.0);
        for (i, (x_fft_i, prev_if_i)) in x_fft
            .iter()
            .zip(self.prev_if.iter())
            .enumerate()
            .take(PITCH_IF_MAX_FREQ)
            .skip(1)
        {
            // C_MULC: prod = X[i] * conj(prev_if[i])
            let prod_r = x_fft_i.re * prev_if_i.re + x_fft_i.im * prev_if_i.im;
            let prod_i = x_fft_i.im * prev_if_i.re - x_fft_i.re * prev_if_i.im;
            // Upstream sums in float, then takes the root and reciprocal in double.
            let energy = 1e-15f32 + prod_r * prod_r + prod_i * prod_i;
            let norm_1 = (1.0f64 / float::sqrt(f64::from(energy))) as f32;
            self.if_features[3 * i - 2] = prod_r * norm_1;
            self.if_features[3 * i - 1] = prod_i * norm_1;
            self.if_features[3 * i] = ((1.0 / 64.0)
                * (10.0 * log10_approx(1e-15 + x_fft_i.re * x_fft_i.re + x_fft_i.im * x_fft_i.im)
                    - 6.0))
                .clamp(-1.0, 1.0);
        }
        self.prev_if[..PITCH_IF_MAX_FREQ].copy_from_slice(&x_fft[..PITCH_IF_MAX_FREQ]);

        // Cepstral features from band energy
        let mut ly = [0.0f32; NB_BANDS];
        let mut log_max: f32 = -2.0;
        let mut follow: f32 = -2.0;
        for i in 0..NB_BANDS {
            ly[i] = log10_approx(1e-2 + ex[i]);
            ly[i] = ly[i].max(log_max - 8.0).max(follow - 2.5);
            log_max = log_max.max(ly[i]);
            follow = (follow - 2.5).max(ly[i]);
        }
        dct(&mut self.features, &ly);
        self.features[0] -= 4.0;

        // LPC from cepstrum
        lpc_from_cepstrum(&mut self.lpc, &self.features);
        for i in 0..LPC_ORDER {
            self.features[NB_BANDS + 2 + i] = self.lpc[i];
        }

        // Shift excitation and LP buffers
        self.exc_buf.copy_within(FRAME_SIZE.., 0);
        self.lp_buf.copy_within(FRAME_SIZE.., 0);

        // Aligned input
        aligned_in[TRAINING_OFFSET..FRAME_SIZE]
            .copy_from_slice(&input[..FRAME_SIZE - TRAINING_OFFSET]);

        // FIR filtering for LP residual
        let mut x = [0.0f32; FRAME_SIZE + LPC_ORDER];
        x[..LPC_ORDER].copy_from_slice(&self.pitch_mem);
        x[LPC_ORDER..LPC_ORDER + FRAME_SIZE].copy_from_slice(&aligned_in);
        self.pitch_mem
            .copy_from_slice(&aligned_in[FRAME_SIZE - LPC_ORDER..FRAME_SIZE]);

        fir::<LPC_ORDER>(
            &x,
            &self.lpc,
            &mut self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            arch,
        );

        for i in 0..FRAME_SIZE {
            self.exc_buf[PITCH_MAX_PERIOD + i] =
                self.lp_buf[PITCH_MAX_PERIOD + i] + 0.7 * self.pitch_filt;
            self.pitch_filt = self.lp_buf[PITCH_MAX_PERIOD + i];
        }

        // Low-pass biquad filter
        let lp_b: [f32; 2] = [-0.84946, 1.0];
        let lp_a: [f32; 2] = [-1.54220, 0.70781];
        // Need to biquad in-place on lp_buf[PITCH_MAX_PERIOD..]
        let mut lp_tmp = [0.0f32; FRAME_SIZE];
        lp_tmp.copy_from_slice(&self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE]);
        biquad(
            &mut self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            &mut self.lp_mem,
            &lp_tmp,
            &lp_b,
            &lp_a,
            FRAME_SIZE,
        );

        // Pitch cross-correlation, normalized in place
        let buf = &self.exc_buf;
        pitch_xcorr(
            &buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            buf,
            &mut self.xcorr_features,
            FRAME_SIZE,
            arch,
        );

        let ener0 = inner_prod(
            &buf[PITCH_MAX_PERIOD..],
            &buf[PITCH_MAX_PERIOD..],
            FRAME_SIZE,
            arch,
        );
        let mut ener1: f64 = f64::from(inner_prod(buf, buf, FRAME_SIZE, arch));

        for (i, xcorr_i) in self.xcorr_features.iter_mut().enumerate() {
            // Upstream adds 1 in float before adding the double `ener1`.
            let ener = f64::from(1.0f32 + ener0) + ener1;
            // C scales, stores the norm and divides in a second loop, with the same rounding.
            *xcorr_i = 2.0 * *xcorr_i / ener as f32;
            ener1 += f64::from(buf[i + FRAME_SIZE]) * f64::from(buf[i + FRAME_SIZE])
                - f64::from(buf[i]) * f64::from(buf[i]);
        }

        // Neural pitch estimation
        self.dnn_pitch =
            self.pitchdnn
                .estimate_pitch(&self.if_features, &self.xcorr_features, arch);

        let octaves = (1.0 / 60.0) * ((f64::from(self.dnn_pitch) + 1.5) * 60.0);
        let pitch = float::floor(0.5 + 256.0 / float::pow(2.0, octaves)) as usize;

        // Frame correlation
        let xx = inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD..],
            &self.lp_buf[PITCH_MAX_PERIOD..],
            FRAME_SIZE,
            arch,
        );
        let yy = inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD - pitch..],
            &self.lp_buf[PITCH_MAX_PERIOD - pitch..],
            FRAME_SIZE,
            arch,
        );
        let xy = inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD..],
            &self.lp_buf[PITCH_MAX_PERIOD - pitch..],
            FRAME_SIZE,
            arch,
        );
        // Upstream computes `1+xx*yy` and `5.f*frame_corr` in float and the rest in double.
        let frame_corr = (f64::from(xy) / float::sqrt(f64::from(1.0f32 + xx * yy))) as f32;
        let frame_corr = (float::log(1.0f64 + float::exp(f64::from(5.0f32 * frame_corr)))
            / float::log(1.0f64 + float::exp(5.0))) as f32;

        self.features[NB_BANDS] = self.dnn_pitch;
        self.features[NB_BANDS + 1] = frame_corr - 0.5;
    }

    /// Computes the [`NB_TOTAL_FEATURES`] features of a 10 ms frame.
    ///
    /// `pcm` is sampled at 16 kHz and has the range of `i16`.
    ///
    /// Upstream C: dnn/lpcnet_enc.c:lpcnet_compute_single_frame_features_float
    pub(crate) fn extract(&mut self, pcm: &[f32], features: &mut [f32], arch: Arch) {
        let mut x = [0.0f32; FRAME_SIZE];
        x[..FRAME_SIZE].copy_from_slice(&pcm[..FRAME_SIZE]);
        let tmp = x;
        preemphasis(&mut x, &mut self.mem_preemph, &tmp, PREEMPHASIS, FRAME_SIZE);
        self.compute_frame_features(&x, arch);
        features[..NB_TOTAL_FEATURES].copy_from_slice(&self.features[..NB_TOTAL_FEATURES]);
    }
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-emphasis filter.
///
/// Upstream C: dnn/lpcnet_enc.c:preemphasis
pub(crate) fn preemphasis(y: &mut [f32], mem: &mut f32, x: &[f32], coef: f32, n: usize) {
    for i in 0..n {
        let yi = x[i] + *mem;
        *mem = -coef * x[i];
        y[i] = yi;
    }
}

/// Biquad IIR filter.
///
/// Upstream C: dnn/lpcnet_enc.c:biquad
fn biquad(y: &mut [f32], mem: &mut [f32; 2], x: &[f32], b: &[f32; 2], a: &[f32; 2], n: usize) {
    let mut mem0 = mem[0];
    let mut mem1 = mem[1];
    for i in 0..n {
        let xi = x[i];
        let yi = x[i] + mem0;
        let mem00 = mem0;
        // Both updates expand `yi` to shorten the dependency chain. The 1e-30 is inaudible, but
        // without it the output for silence changes.
        mem0 = (b[0] - a[0]) * xi + mem1 - a[0] * mem0;
        mem1 = (b[1] - a[1]) * xi + 1e-30 - a[1] * mem00;
        y[i] = yi;
    }
    mem[0] = mem0;
    mem[1] = mem1;
}

/// Upstream C: dnn/lpcnet_enc.c:celt_log10
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
fn log10_approx(x: f32) -> f32 {
    0.30102999566 * log2(x)
}
