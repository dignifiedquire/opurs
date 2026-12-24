//! Detection of pure tones.
//!
//! Upstream C: `celt/celt_encoder.c`

use std::array;

/// Lags the tone detector correlates a frame at: none, and the powers of two up to twice its
/// longest delay.
const TONE_LAGS: usize = if cfg!(feature = "qext") { 9 } else { 8 };

/// Values past a frame [`correlate_delays`] reads and ignores.
const TONE_PADDING: usize = 1 << (TONE_LAGS - 2);

/// Sums the products of the `len` samples in `x` with themselves for every delay the tone detector
/// may try, each twice the one before.
///
/// Each delay has the sums at a lag of zero, of the delay and of twice the delay.
// Every sum waits for its own previous value, so all of them together take as long as one.
fn correlate_delays(x: &[f32], len: usize) -> [[f32; 3]; TONE_LAGS - 2] {
    let delayed: [&[f32]; TONE_LAGS] = array::from_fn(|k| &x[(1 << k) >> 1..][..len]);
    let mut sums = [0.0f32; TONE_LAGS];
    let mut correlations = [[0.0f32; 3]; TONE_LAGS - 2];
    let mut start = 0;
    for (k, correlations) in correlations.iter_mut().enumerate().rev() {
        let end = len.saturating_sub(2 << k);
        for i in start..end {
            for lag in 0..TONE_LAGS {
                sums[lag] += x[i] * delayed[lag][i];
            }
        }
        *correlations = [sums[0], sums[k + 1], sums[k + 2]];
        start = end;
    }
    correlations
}

/// 2nd-order LPC analysis using the forward/backward covariance method.
///
/// `correlations` holds the sums [`correlate_delays`] returns for `delay`.
///
/// Returns `true` on failure (ill-conditioned).
///
/// Upstream C: celt/celt_encoder.c:tone_lpc
fn tone_lpc(x: &[f32], delay: usize, correlations: [f32; 3], lpc: &mut [f32; 2]) -> bool {
    let [r00, r01, r02] = correlations;
    let [head0, head1] = [&x[..delay], &x[delay..][..delay]];
    let [tail0, tail1] = [&x[x.len() - 2 * delay..][..delay], &x[x.len() - delay..]];
    let mut edges = [0.0f32; 3];
    for i in 0..delay {
        edges[0] += tail0[i] * tail0[i] - head0[i] * head0[i];
        edges[1] += tail1[i] * tail1[i] - head1[i] * head1[i];
        edges[2] += tail0[i] * tail1[i] - head0[i] * head1[i];
    }
    let r11 = r00 + edges[0];
    let r22 = r11 + edges[1];
    let r12 = r01 + edges[2];
    // Reverse and sum to get the backward contribution.
    // C: R00=r00+r22, R01=r01+r12, R11=2*r11, R02=2*r02, R12=r12+r01, R22=r00+r22
    // Note: R01 == R12, R00 == R22.
    let r00 = r00 + r22;
    let r01 = r01 + r12;
    let r11 = 2.0 * r11;
    let r02 = 2.0 * r02;
    // r12_combined = r12 + r01_original, but since r01_combined = r01_orig + r12,
    // we have r12_combined == r01_combined.

    // Solve A*x=b, where A=[r00, r01; r01, r11] and b=[r02; r12].
    // Since r12_combined == r01, we use r01 for both.
    let den = r00 * r11 - r01 * r01;
    if den < 0.001 * (r00 * r11) {
        return true; // fail
    }
    let num1 = r02 * r11 - r01 * r01; // r01 * r12, but r12 == r01
    if num1 >= den {
        lpc[1] = 1.0;
    } else if num1 <= -den {
        lpc[1] = -1.0;
    } else {
        lpc[1] = num1 / den;
    }
    let num0 = r00 * r01 - r02 * r01; // r00 * r12 - r02 * r01, but r12 == r01
    if 0.5 * num0 >= den {
        lpc[0] = 1.999999;
    } else if 0.5 * num0 <= -den {
        lpc[0] = -1.999999;
    } else {
        lpc[0] = num0 / den;
    }
    false // success
}

/// Result of [`tone_detect`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tone {
    /// Frequency in radians per sample, or -1 without a tone.
    pub freq: f32,
    /// How close the frame is to a pure tone, from 0 to 1.
    pub toneishness: f32,
}

/// Detects pure or nearly pure tones to prevent them from causing
/// problems with the encoder. `scratch` holds at least `n + TONE_PADDING` values.
///
/// Upstream C: celt/celt_encoder.c:tone_detect
#[must_use]
pub(crate) fn tone_detect(
    input: &[f32],
    channels: usize,
    n: usize,
    fs: i32,
    scratch: &mut [f32],
) -> Tone {
    let mut delay: usize = 1;
    let mut lpc = [0.0f32; 2];
    let padded = &mut scratch[..n + TONE_PADDING];
    // C's shifts are no-ops in the float build, so stereo sums the channels.
    if channels == 2 {
        let (left, right) = input[..2 * n].split_at(n);
        let sum = &mut padded[..n];
        for i in 0..n {
            sum[i] = left[i] + right[i];
        }
    } else {
        padded[..n].copy_from_slice(&input[..n]);
    }
    let correlations = correlate_delays(padded, n);
    let x = &padded[..n];
    let mut fail = tone_lpc(x, delay, correlations[0], &mut lpc);
    // If our LPC filter resonates too close to DC, retry with down-sampling.
    while delay <= (fs / 3000) as usize && (fail || (lpc[0] > 1.0 && lpc[1] < 0.0)) {
        delay *= 2;
        fail = tone_lpc(x, delay, correlations[delay.ilog2() as usize], &mut lpc);
    }
    // Check that our filter has complex roots.
    // C's 3.999999 constant and acos are double precision.
    if !fail && f64::from(lpc[0] * lpc[0]) + 3.999999 * f64::from(lpc[1]) < 0.0 {
        Tone {
            freq: (f64::from(0.5 * lpc[0]).acos() / delay as f64) as f32,
            // Squared radius of the poles.
            toneishness: -lpc[1],
        }
    } else {
        Tone {
            freq: -1.0,
            toneishness: 0.0,
        }
    }
}
