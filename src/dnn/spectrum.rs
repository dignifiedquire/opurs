//! Frequency-domain DSP for the DNN subsystem.
//!
//! Provides the FFT and DCT, and with `deep-plc` the cepstral analysis of the LPCNet encoder.
// Upstream C: `dnn/freq.c`, `dnn/freq.h`

use num_complex::Complex32;

use super::spectrum_tables::{DCT_TABLE, kfft};
use crate::float;

#[cfg(feature = "deep-plc")]
mod cepstrum;
#[cfg(feature = "deep-plc")]
pub use cepstrum::NB_FEATURES;
#[cfg(feature = "deep-plc")]
pub(crate) use cepstrum::{
    LPC_ORDER, PREEMPHASIS, apply_window, burg_cepstral_analysis, compute_band_energy,
    lpc_from_cepstrum,
};

// --- Constants ---

/// Frame size in 5ms units.
pub(crate) const FRAME_SIZE_5MS: usize = 2;
/// Overlap size in 5ms units.
pub(crate) const OVERLAP_SIZE_5MS: usize = 2;

/// Samples per 5ms unit at 16 kHz.
const SAMPLES_PER_5MS: usize = 80;

/// Frame size in samples (160 at 16 kHz).
pub(crate) const FRAME_SIZE: usize = SAMPLES_PER_5MS * FRAME_SIZE_5MS;
/// Overlap size in samples (160 at 16 kHz).
pub(crate) const OVERLAP_SIZE: usize = SAMPLES_PER_5MS * OVERLAP_SIZE_5MS;
/// Window size in samples (320 at 16 kHz).
pub(crate) const WINDOW_SIZE: usize = FRAME_SIZE + OVERLAP_SIZE;
/// Frequency bins (half window + 1 = 161).
pub(crate) const FREQ_SIZE: usize = WINDOW_SIZE / 2 + 1;

/// Number of frequency bands.
pub(crate) const NB_BANDS: usize = 18;

// --- FFT ---

/// Computes the FFT of [`WINDOW_SIZE`] real samples, and writes [`FREQ_SIZE`] complex bins.
// Upstream C: dnn/freq.c:forward_transform
pub(crate) fn forward_transform(out: &mut [Complex32], input: &[f32]) {
    let fft_state = kfft();
    let mut y = [Complex32::ZERO; WINDOW_SIZE];
    // As `FftState::transform`, with the input scaled straight into bit-reversed order.
    for (i, &rev) in fft_state.bitrev.iter().enumerate() {
        y[rev as usize] = fft_state.scale * Complex32::new(input[i], 0.0);
    }
    fft_state.transform_in_place(&mut y);
    out[..FREQ_SIZE].copy_from_slice(&y[..FREQ_SIZE]);
}

// --- DCT ---

/// Computes the type-II DCT of [`NB_BANDS`] values.
// Upstream C: dnn/freq.c:dct
pub(crate) fn dct(out: &mut [f32], input: &[f32]) {
    // C: sum * sqrt(2./NB_BANDS) — sqrt in double, multiply in double
    let scale = float::sqrt(2.0f64 / NB_BANDS as f64);
    for i in 0..NB_BANDS {
        let mut sum = 0.0f32;
        for j in 0..NB_BANDS {
            sum += input[j] * DCT_TABLE[j * NB_BANDS + i];
        }
        out[i] = (f64::from(sum) * scale) as f32;
    }
}
