//! Detection of transients.
//!
//! Upstream C: `celt/celt_encoder.c`

use std::array;

use crate::celt::{encoder::MAX_BANDS, math::sqrt};

/// Computes the energy that masks each pair of samples in `C` channels.
///
/// Returns the total energy of each channel, and the largest of its masking energies.
// Every step of the filters waits for the one before it, so more channels take no longer.
#[inline]
fn compute_masking<const C: usize>(
    channels: [&[[f32; 2]]; C],
    forward_decay: f32,
    masking: &mut [[f32; C]],
) -> ([f32; C], [f32; C]) {
    // First few samples are unreliable because filter memory isn't propagated.
    const UNRELIABLE_PAIRS: usize = 6;
    // `map` is not inlined in every build, and the loop then checks every index.
    let channels: [&[[f32; 2]]; C] = array::from_fn(|c| &channels[c][..masking.len()]);
    let (mut mem0, mut mem1) = ([0.0f32; C], [0.0f32; C]);
    let (mut decayed, mut total) = ([0.0f32; C], [0.0f32; C]);
    for (i, masking) in masking.iter_mut().enumerate() {
        // High-pass filter: (1 - 2*z^-1 + z^-2) / (1 - z^-1 + .5*z^-2).
        let mut pair = [[0.0f32; C]; 2];
        for (k, y) in pair.iter_mut().enumerate() {
            for c in 0..C {
                let x = channels[c][i][k];
                y[c] = mem0[c] + x;
                let mem00 = mem0[c];
                mem0[c] = mem00 - x + 0.5f32 * mem1[c];
                mem1[c] = x - mem00;
            }
        }
        let [y0, y1] = pair;
        for c in 0..C {
            let energy = if i < UNRELIABLE_PAIRS {
                0.0
            } else {
                y0[c] * y0[c] + y1[c] * y1[c]
            };
            total[c] += energy;
            // Forward pass to compute the post-echo threshold.
            decayed[c] = energy + (1.0f32 - forward_decay) * decayed[c];
            masking[c] = forward_decay * decayed[c];
        }
    }
    let (mut decayed, mut max) = ([0.0f32; C], [0.0f32; C]);
    // Backward pass to compute the pre-echo threshold: 13.9 dB/ms.
    for masking in masking.iter_mut().rev() {
        for c in 0..C {
            decayed[c] = masking[c] + 0.875f32 * decayed[c];
            masking[c] = 0.125f32 * decayed[c];
            max[c] = if max[c] > masking[c] {
                max[c]
            } else {
                masking[c]
            };
        }
    }
    (total, max)
}

/// Returns the frame energy over the harmonic mean of the masking energies of each channel, as a
/// bitrate-normalized temporal noise-to-mask ratio.
fn compute_mask_metrics<const C: usize>(
    channels: [&[[f32; 2]]; C],
    forward_decay: f32,
    scratch: &mut [f32],
) -> [i32; C] {
    // Table of 6*64/x, trained on real data to minimize average error.
    const INV_TABLE: [u8; 128] = [
        255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25, 23, 22, 21, 20, 19, 18,
        17, 16, 16, 15, 15, 14, 13, 13, 12, 12, 12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9,
        8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5,
        5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    ];
    let len2 = channels[0].len();
    let masking = &mut scratch.as_chunks_mut().0[..len2];
    let (total, max) = compute_masking(channels, forward_decay, masking);
    array::from_fn(|c| {
        // As a compromise with the old transient detector, frame energy is the
        // geometric mean of total energy and half the local max.
        // C's `.5` is a double, so the scaling and the root are in double precision.
        let mean = (f64::from(total[c] * max[c]) * 0.5 * (len2 as f64)).sqrt() as f32;
        // Inverse of mean energy (floating-point equivalent of Q15+6 path).
        let norm = len2 as f32 / (1e-15f32 + mean);
        // NaNs here indicate severe upstream-state corruption.
        assert!(!masking[0][c].is_nan());
        assert!(!norm.is_nan());
        // Compute harmonic mean while discarding unreliable boundaries.
        // Data is smooth enough here that taking 1/4 samples is sufficient.
        let unmask: i32 = masking[12..len2 - 5]
            .iter()
            .step_by(4)
            .map(|masking| {
                // The conversion rounds down as C's `floor` does, because no value is negative.
                let id = (64.0 * norm * (masking[c] + 1e-15f32)) as i32;
                i32::from(INV_TABLE[id.clamp(0, 127) as usize])
            })
            .sum();
        // Normalize and compensate for:
        // - 1/4 sample stride
        // - factor of 6 baked into INV_TABLE
        64 * unmask * 4 / (6 * (len2 as i32 - 17))
    })
}

/// Coding of weak transients.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WeakTransients {
    /// They code as short blocks, as all transients do.
    ShortBlocks,
    /// They code as a long block, to keep the energy stable at low bitrates.
    LongBlock,
}

/// Result of [`transient_analysis`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TransientAnalysis {
    /// The frame codes as short blocks.
    pub is_transient: bool,
    /// The frame has a transient that codes as a long block.
    pub is_weak: bool,
    /// Strength of the transient, from 0 to 1.
    pub tf_estimate: f32,
    /// Channel with the strongest transient.
    pub tf_chan: usize,
}

/// Decides whether a frame codes as short blocks. `scratch` holds at least `len` values.
///
/// Upstream C: celt/celt_encoder.c:transient_analysis
#[must_use]
pub fn transient_analysis(
    in_0: &[f32],
    len: i32,
    channels: i32,
    weak_transients: WeakTransients,
    tone_freq: f32,
    toneishness: f32,
    scratch: &mut [f32],
) -> TransientAnalysis {
    let mut is_transient: bool;
    let mut is_weak = false;
    let mut mask_metric: i32 = 0;
    let mut tf_chan = 0;

    // Forward masking: 6.7 dB/ms.
    let mut forward_decay: f32 = 0.0625f32;
    // For lower bitrates, be more conservative (3.3 dB/ms forward masking).
    // This avoids coding weak transients at very low bitrate where they can
    // cause unstable energy and/or partial collapse.
    if weak_transients == WeakTransients::LongBlock {
        forward_decay = 0.03125f32;
    }
    let (first, second) = in_0.split_at(len as usize);
    let first = first.as_chunks().0;
    let metrics = if channels == 2 {
        let second = second[..len as usize].as_chunks().0;
        compute_mask_metrics([first, second], forward_decay, scratch)
    } else {
        let [metric] = compute_mask_metrics([first], forward_decay, scratch);
        [metric, 0]
    };
    for (c, metric) in metrics.into_iter().enumerate() {
        if metric > mask_metric {
            tf_chan = c;
            mask_metric = metric;
        }
    }
    is_transient = mask_metric > 200;
    // Prevent the transient detector from confusing the partial cycle of a
    // very low frequency tone with a transient.
    if toneishness > 0.98 && tone_freq < 0.026 {
        is_transient = false;
        mask_metric = 0;
    }
    // For low bitrates, classify weak transients separately so later stages
    // can avoid partial-collapse artifacts.
    if weak_transients == WeakTransients::LongBlock && is_transient && mask_metric < 600 {
        is_transient = false;
        is_weak = true;
    }
    // Arbitrary metric used for VBR boost behavior.
    let tf_max: f32 = if 0 as f32 > sqrt((27 * mask_metric) as f32) - 42_f32 {
        0 as f32
    } else {
        sqrt((27 * mask_metric) as f32) - 42_f32
    };
    let tf_estimate = (if f64::from(0)
        > f64::from(0.0069f64 as f32 * (if 163_f32 < tf_max { 163_f32 } else { tf_max })) - 0.139f64
    {
        f64::from(0)
    } else {
        f64::from(0.0069f64 as f32 * (if 163_f32 < tf_max { 163_f32 } else { tf_max })) - 0.139f64
    })
    // here, a 64-bit sqrt __should__ be used
    .sqrt() as f32;
    TransientAnalysis {
        is_transient,
        is_weak,
        tf_estimate,
        tf_chan,
    }
}

/// Returns whether the band energies rise as suddenly as in a transient.
///
/// Upstream C: celt/celt_encoder.c:patch_transient_decision
#[must_use]
pub(crate) fn patch_transient_decision(
    new_e: &[f32],
    old_e: &[f32],
    nb_ebands: i32,
    start: i32,
    end: i32,
    channels: i32,
) -> bool {
    let mut i: i32;
    let mut c: i32;
    let mut mean_diff: f32 = 0 as f32;
    let mut spread_old = [0.0f32; MAX_BANDS];
    // Apply an aggressive (-6 dB/Bark) spreading to old-frame energies to
    // avoid false positives caused by irrelevant narrowband peaks.
    if channels == 1 {
        spread_old[start as usize] = old_e[start as usize];
        i = start + 1;
        while i < end {
            spread_old[i as usize] = if spread_old[(i - 1) as usize] - 1.0f32 > old_e[i as usize] {
                spread_old[(i - 1) as usize] - 1.0f32
            } else {
                old_e[i as usize]
            };
            i += 1;
        }
    } else {
        spread_old[start as usize] = if old_e[start as usize] > old_e[(start + nb_ebands) as usize]
        {
            old_e[start as usize]
        } else {
            old_e[(start + nb_ebands) as usize]
        };
        i = start + 1;
        while i < end {
            spread_old[i as usize] = if spread_old[(i - 1) as usize] - 1.0f32
                > (if old_e[i as usize] > old_e[(i + nb_ebands) as usize] {
                    old_e[i as usize]
                } else {
                    old_e[(i + nb_ebands) as usize]
                }) {
                spread_old[(i - 1) as usize] - 1.0f32
            } else if old_e[i as usize] > old_e[(i + nb_ebands) as usize] {
                old_e[i as usize]
            } else {
                old_e[(i + nb_ebands) as usize]
            };
            i += 1;
        }
    }
    i = end - 2;
    while i >= start {
        spread_old[i as usize] = if spread_old[i as usize] > spread_old[(i + 1) as usize] - 1.0f32 {
            spread_old[i as usize]
        } else {
            spread_old[(i + 1) as usize] - 1.0f32
        };
        i -= 1;
    }
    // Compute mean increase versus spread old energies.
    c = 0;
    loop {
        i = if 2 > start { 2 } else { start };
        while i < end - 1 {
            let x1: f32 = if 0 as f32 > new_e[(i + c * nb_ebands) as usize] {
                0 as f32
            } else {
                new_e[(i + c * nb_ebands) as usize]
            };
            let x2: f32 = if 0 as f32 > spread_old[i as usize] {
                0 as f32
            } else {
                spread_old[i as usize]
            };
            mean_diff += if 0 as f32 > x1 - x2 {
                0 as f32
            } else {
                x1 - x2
            };
            i += 1;
        }
        c += 1;
        if c >= channels {
            break;
        }
    }
    mean_diff /= (channels * (end - 1 - (if 2 > start { 2 } else { start }))) as f32;
    mean_diff > 1.0f32
}
