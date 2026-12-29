//! Band energies, normalization and spreading.
// Upstream C: `celt/bands.c`
// Upstream C: `celt/celt.h`

use core::{f32::consts::SQRT_2, ops::Range};

use crate::{
    arch::Arch,
    celt::{
        comb_filter::Tapset,
        encoder::{Encoder, MAX_BANDS},
        energy_quantizer::E_MEANS,
        math::{Q15ONE, exp2, lcg_rand, rsqrt, sqrt, udiv},
        mode::{BandRange, CustomMode},
        pitch::{inner_prod, max32, min32},
        vq::renormalise_vector,
    },
};

/// Strength of the rotation that spreads the pulses of a band over its bins.
// Upstream C: celt/bands.h:SPREAD_NONE
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Spread {
    None,
    Light,
    Normal,
    Aggressive,
}

impl Spread {
    /// Returns the strength for a symbol of [`SPREAD_ICDF`].
    #[must_use]
    pub(crate) fn from_symbol(symbol: i32) -> Self {
        match symbol {
            0 => Self::None,
            1 => Self::Light,
            2 => Self::Normal,
            _ => Self::Aggressive,
        }
    }
}

/// Whether [`Encoder::spreading_decision`] also chooses the taps of the prefilter.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum TapsetChoice {
    Keep,
    Update,
}

/// Distribution of the spread, 7, 2, 21 and 2 of 32.
// Upstream C: celt/celt.h:spread_icdf
pub(crate) const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];

/// Returns the number of `thresholds` that `val` reaches.
///
/// The result stays at `prev` until `val` passes a threshold next to it by the `hysteresis`.
// Upstream C: celt/bands.c:hysteresis_decision
#[must_use]
pub(crate) fn hysteresis_decision(
    val: f32,
    thresholds: &[f32],
    hysteresis: &[f32],
    prev: usize,
) -> usize {
    let mut i = 0;
    while i < thresholds.len() {
        if val < thresholds[i] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev] + hysteresis[prev] {
        i = prev;
    }
    if i < prev && val > thresholds[prev - 1] - hysteresis[prev - 1] {
        i = prev;
    }
    i
}

/// Computes the amplitude (sqrt energy) in each of the first `end` bands of each channel.
// Upstream C: celt/bands.c:compute_band_energies
pub(crate) fn compute_band_energies(
    m: &CustomMode,
    x: &[f32],
    band_e: &mut [f32],
    end: usize,
    channels: usize,
    lm: i32,
    arch: Arch,
) {
    let n = m.short_mdct_size << lm;
    for ch in 0..channels {
        for i in 0..end {
            let bins = m.band_bins(i, lm);
            let band = &x[ch * n..][bins];
            band_e[i + ch * m.nb_ebands] =
                sqrt(1e-27f32 + inner_prod(band, band, band.len(), arch));
        }
    }
}

/// Normalizes each band such that the energy in each band is equal to 1.
///
/// `freq` is the spectrum, and `band_e` the square root of the energy for each
/// band. This covers the first `end` bands of each channel.
// Upstream C: celt/bands.c:normalise_bands
pub(crate) fn normalise_bands(
    m: &CustomMode,
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: usize,
    channels: usize,
    lm: i32,
) {
    let n = m.short_mdct_size << lm;
    for ch in 0..channels {
        for i in 0..end {
            let g = 1.0f32 / (1e-27f32 + band_e[i + ch * m.nb_ebands]);
            let bins = m.band_bins(i, lm);
            for (x, &f) in x[ch * n..][bins.clone()]
                .iter_mut()
                .zip(&freq[ch * n..][bins])
            {
                *x = f * g;
            }
        }
    }
}

/// Denormalizes each band of `freq` to restore full amplitude.
///
/// This scales the bands in place. It clears the bins after them, and those
/// that `downsample` removes. The bins before them are cleared too, unless
/// `bands` starts at 0.
///
/// `blocks` is the number of short blocks a frame of this size has.
// Upstream C: celt/bands.c:denormalise_bands
#[inline]
pub(crate) fn denormalise_bands(
    m: &CustomMode,
    freq: &mut [f32],
    band_log_e: &[f32],
    bands: Range<usize>,
    blocks: usize,
    downsample: usize,
) {
    debug_assert!(bands.start <= bands.end);
    let limit = |band: usize| blocks * m.ebands[band] as usize;
    let (first, end) = (limit(bands.start), limit(bands.end));
    let mut bound = end;
    if downsample != 1 {
        bound = bound.min(blocks * m.short_mdct_size / downsample);
    }
    // The first QEXT band starts after the bands of the base mode, which stay.
    if bands.start != 0 {
        freq[..first].fill(0.0);
    }
    let mut rest = &mut freq[first..end];
    for i in bands {
        let (band, next) = rest.split_at_mut(blocks * m.band_width(i) as usize);
        let lg = band_log_e[i] + E_MEANS[i];
        let g = exp2(if 32.0 < lg { 32.0 } else { lg });
        for f in band {
            *f *= g;
        }
        rest = next;
    }
    freq[bound..].fill(0.0);
}

/// Prevents energy collapse for transients with multiple short MDCTs.
///
/// This fills the short blocks coded without pulses with noise.
/// `collapse_masks` has a bit for each block that has pulses. The noise stays
/// below the energy that the band had in the last two frames.
// Upstream C: celt/bands.c:anti_collapse
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn anti_collapse(
    range: &BandRange<'_>,
    x: &mut [f32],
    collapse_masks: &[u8],
    log_e: &[f32],
    prev1log_e: &[f32],
    prev2log_e: &[f32],
    pulses: &[i32; MAX_BANDS],
    mut seed: u32,
    arch: Arch,
) {
    let &BandRange {
        mode:
            &CustomMode {
                ebands,
                nb_ebands,
                short_mdct_size,
                ..
            },
        start,
        end,
        lm,
        channels,
    } = range;
    let size = short_mdct_size << lm;
    for i in start..end {
        let first = ebands[i] as usize;
        let width = ebands[i + 1] as usize - first;
        // The depth is in eighths of a bit for each bin.
        let depth = (udiv((1 + pulses[i]) as u32, width as u32) >> lm) as i32;
        let thresh = 0.5f32 * exp2(-0.125f32 * depth as f32);
        let sqrt_1 = rsqrt((width << lm) as f32);
        for ch in 0..channels {
            let band = i + ch * nb_ebands;
            let (mut prev1, mut prev2) = (prev1log_e[band], prev2log_e[band]);
            if channels == 1 {
                prev1 = max32(prev1, prev1log_e[i + nb_ebands]);
                prev2 = max32(prev2, prev2log_e[i + nb_ebands]);
            }
            let ediff = max32(0.0, log_e[band] - min32(prev1, prev2));
            // Short blocks have another scale than long ones, so `r` has a factor of
            // `sqrt(1 << lm)`. Only frames of 10 and 20 ms have this noise.
            let mut r = 2.0f32 * exp2(-ediff);
            if lm == 3 {
                r *= SQRT_2;
            }
            r = min32(thresh, r) * sqrt_1;
            let mask = collapse_masks[i * channels + ch];
            let coefs = &mut x[ch * size + (first << lm)..][..width << lm];
            let mut has_noise = false;
            for block in 0..1usize << lm {
                if mask & 1 << block == 0 {
                    for coef in coefs[block..].iter_mut().step_by(1 << lm) {
                        seed = lcg_rand(seed);
                        *coef = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    has_noise = true;
                }
            }
            if has_noise {
                renormalise_vector(coefs, Q15ONE, arch);
            }
        }
    }
}

impl Encoder {
    /// Decides whether we should spread the pulses in the current frame.
    ///
    /// The decision follows from the peaks of the normalized bands in `x`.
    // Upstream C: celt/bands.c:spreading_decision
    pub(crate) fn spreading_decision(
        &mut self,
        x: &[f32],
        tapset_choice: TapsetChoice,
        end: usize,
        lm: i32,
        spread_weight: &[i32; MAX_BANDS],
    ) -> Spread {
        let m = self.mode;
        let channels = self.stream_channels;
        let mut sum: i32 = 0;
        let mut nb_bands: i32 = 0;
        let mut hf_sum: i32 = 0;
        debug_assert!(end > 0);
        let size = m.short_mdct_size << lm;
        if m.band_width(end - 1) << lm <= 8 {
            return Spread::None;
        }
        for ch in 0..channels {
            for i in 0..end {
                let band = &x[ch * size..][m.band_bins(i, lm)];
                let n = band.len() as i32;
                if n > 8 {
                    // The bins below 1/4, 1/16 and 1/64 of the mean energy show how peaky the band
                    // is.
                    let mut tcount: [i32; 3] = [0, 0, 0];
                    for &xv in band {
                        let x2_n = xv * xv * n as f32;
                        if x2_n < 0.25f32 {
                            tcount[0] += 1;
                        }
                        if x2_n < 0.0625f32 {
                            tcount[1] += 1;
                        }
                        if x2_n < 0.015625f32 {
                            tcount[2] += 1;
                        }
                    }
                    // The taps follow the last three bands, from 9.6 kHz on.
                    if i + 4 > m.nb_ebands {
                        hf_sum = (hf_sum as u32)
                            .wrapping_add(udiv((32 * (tcount[1] + tcount[0])) as u32, n as u32))
                            as i32;
                    }
                    let tmp = i32::from(2 * tcount[2] >= n)
                        + i32::from(2 * tcount[1] >= n)
                        + i32::from(2 * tcount[0] >= n);
                    sum += tmp * spread_weight[i];
                    nb_bands += spread_weight[i];
                }
            }
        }
        if tapset_choice == TapsetChoice::Update {
            if hf_sum != 0 {
                let hf_bands = channels * (4 + end - m.nb_ebands);
                hf_sum = udiv(hf_sum as u32, hf_bands as u32) as i32;
            }
            self.hf_average = (self.hf_average + hf_sum) >> 1;
            hf_sum = self.hf_average;
            if self.tapset_decision == Tapset::Narrow {
                hf_sum += 4;
            } else if self.tapset_decision == Tapset::Wide {
                hf_sum -= 4;
            }
            self.tapset_decision = if hf_sum > 22 {
                Tapset::Narrow
            } else if hf_sum > 18 {
                Tapset::Medium
            } else {
                Tapset::Wide
            };
        }
        debug_assert!(nb_bands > 0);
        debug_assert!(sum >= 0);
        sum = udiv((sum << 8) as u32, nb_bands as u32) as i32;
        sum = (sum + self.tonal_average) >> 1;
        self.tonal_average = sum;
        // The last decision counts for a quarter, so that the spread does not toggle.
        sum = (3 * sum + (((3 - self.spread_decision as i32) << 7) + 64) + 2) >> 2;
        if sum < 80 {
            Spread::Aggressive
        } else if sum < 256 {
            Spread::Normal
        } else if sum < 384 {
            Spread::Light
        } else {
            Spread::None
        }
    }
}
