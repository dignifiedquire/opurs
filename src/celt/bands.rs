//! Band energies, normalization and spreading.
//!
//! Upstream C: `celt/bands.c`
//! Upstream C: `celt/celt.h`

use std::f32::consts::SQRT_2;

use crate::{
    arch::Arch,
    celt::{
        comb_filter::Tapset,
        encoder::Encoder,
        energy_quantizer::E_MEANS,
        math::{Q15ONE, exp2, lcg_rand, rsqrt, sqrt, udiv},
        mode::CustomMode,
        pitch::inner_prod,
        vq::renormalise_vector,
    },
};

/// Strength of the rotation that spreads the pulses of a band over its bins.
///
/// Upstream C: celt/bands.h:SPREAD_NONE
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

/// Upstream C: celt/celt.h:spread_icdf
pub(crate) const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];

/// Upstream C: celt/bands.c:hysteresis_decision
#[must_use]
pub(crate) fn hysteresis_decision(
    val: f32,
    thresholds: &[f32],
    hysteresis: &[f32],
    n: i32,
    prev: i32,
) -> i32 {
    let mut i: i32 = 0;
    while i < n {
        if val < thresholds[i as usize] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev as usize] + hysteresis[prev as usize] {
        i = prev;
    }
    if i < prev && val > thresholds[(prev - 1) as usize] - hysteresis[(prev - 1) as usize] {
        i = prev;
    }
    i
}

/// Upstream C: celt/bands.c:compute_band_energies
pub(crate) fn compute_band_energies(
    m: &CustomMode,
    x: &[f32],
    band_e: &mut [f32],
    end: i32,
    channels: i32,
    lm: i32,
    _arch: Arch,
) {
    let ebands = &m.ebands;
    let n = m.short_mdct_size << lm;
    let mut ch = 0;
    loop {
        let mut i = 0;
        while i < end {
            let band_off = (ch * n + (i32::from(ebands[i as usize]) << lm)) as usize;
            let band_len = ((i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize]))
                << lm) as usize;
            let sum = 1e-27f32
                + inner_prod(
                    &x[band_off..band_off + band_len],
                    &x[band_off..band_off + band_len],
                    band_len,
                    _arch,
                );
            band_e[(i + ch * m.nb_ebands as i32) as usize] = sqrt(sum);
            i += 1;
        }
        ch += 1;
        if ch >= channels {
            break;
        }
    }
}

/// Upstream C: celt/bands.c:normalise_bands
pub(crate) fn normalise_bands(
    m: &CustomMode,
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: i32,
    channels: i32,
    m_blocks: i32,
) {
    let ebands = &m.ebands;
    let n = m_blocks * m.short_mdct_size;
    let mut ch = 0;
    loop {
        let mut i = 0;
        while i < end {
            let g = 1.0f32 / (1e-27f32 + band_e[(i + ch * m.nb_ebands as i32) as usize]);
            let band_start = (m_blocks * i32::from(ebands[i as usize]) + ch * n) as usize;
            let band_end = (m_blocks * i32::from(ebands[(i + 1) as usize]) + ch * n) as usize;
            for (xv, &f) in x[band_start..band_end]
                .iter_mut()
                .zip(&freq[band_start..band_end])
            {
                *xv = f * g;
            }
            i += 1;
        }
        ch += 1;
        if ch >= channels {
            break;
        }
    }
}

/// Scales the normalized bands of `freq` in place, and clears the rest of it.
///
/// Upstream C: celt/bands.c:denormalise_bands
#[inline]
pub(crate) fn denormalise_bands(
    m: &CustomMode,
    freq: &mut [f32],
    band_log_e: &[f32],
    start: i32,
    end: i32,
    m_blocks: i32,
    downsample: i32,
) {
    let ebands = &m.ebands;
    let n = m_blocks * m.short_mdct_size;
    let mut bound = m_blocks * i32::from(ebands[end as usize]);
    if downsample != 1 {
        bound = if bound < n / downsample {
            bound
        } else {
            n / downsample
        };
    }
    let start_bin = (m_blocks * i32::from(ebands[start as usize])) as usize;
    if start != 0 {
        freq[..start_bin].fill(0.0);
    }
    let end_bin = (m_blocks * i32::from(ebands[end as usize])) as usize;
    let freq_band = &mut freq[start_bin..end_bin];
    let mut off = 0usize;
    for i in start..end {
        let band_len = (m_blocks
            * (i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize])))
            as usize;
        let lg = band_log_e[i as usize] + E_MEANS[i as usize];
        let g = exp2(if 32.0 < lg { 32.0f32 } else { lg });
        for f in &mut freq_band[off..off + band_len] {
            *f *= g;
        }
        off += band_len;
    }
    debug_assert!(start <= end);
    freq[bound as usize..].fill(0.0);
}

/// Upstream C: celt/bands.c:anti_collapse
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn anti_collapse(
    m: &CustomMode,
    x_: &mut [f32],
    collapse_masks: &mut [u8],
    lm: i32,
    channels: i32,
    size: i32,
    start: i32,
    end: i32,
    log_e: &[f32],
    prev1log_e: &[f32],
    prev2log_e: &[f32],
    pulses: &[i32],
    mut seed: u32,
    arch: Arch,
) {
    let mut i = start;
    while i < end {
        let n0 = i32::from(m.ebands[(i + 1) as usize]) - i32::from(m.ebands[i as usize]);
        let depth = (udiv(
            (1 + pulses[i as usize]) as u32,
            (i32::from(m.ebands[(i + 1) as usize]) - i32::from(m.ebands[i as usize])) as u32,
        ) >> lm) as i32;
        let thresh = 0.5f32 * exp2(-0.125f32 * depth as f32);
        let sqrt_1 = rsqrt((n0 << lm) as f32);
        let mut ch = 0;
        loop {
            let mut prev1 = prev1log_e[(ch * m.nb_ebands as i32 + i) as usize];
            let mut prev2 = prev2log_e[(ch * m.nb_ebands as i32 + i) as usize];
            if channels == 1 {
                prev1 = if prev1 > prev1log_e[(m.nb_ebands as i32 + i) as usize] {
                    prev1
                } else {
                    prev1log_e[(m.nb_ebands as i32 + i) as usize]
                };
                prev2 = if prev2 > prev2log_e[(m.nb_ebands as i32 + i) as usize] {
                    prev2
                } else {
                    prev2log_e[(m.nb_ebands as i32 + i) as usize]
                };
            }
            let ediff = log_e[(ch * m.nb_ebands as i32 + i) as usize]
                - (if prev1 < prev2 { prev1 } else { prev2 });
            let ediff = if 0.0f32 > ediff { 0.0f32 } else { ediff };
            let mut r = 2.0f32 * exp2(-ediff);
            if lm == 3 {
                r *= SQRT_2;
            }
            r = if thresh < r { thresh } else { r };
            r *= sqrt_1;
            let x_off = (ch * size + (i32::from(m.ebands[i as usize]) << lm)) as usize;
            let x_len = (n0 << lm) as usize;
            let mut renormalize = false;
            let x_sub = &mut x_[x_off..x_off + x_len];
            for k in 0..(1i32 << lm) {
                if i32::from(collapse_masks[(i * channels + ch) as usize]) & (1) << k == 0 {
                    for j in 0..n0 {
                        seed = lcg_rand(seed);
                        x_sub[((j << lm) + k) as usize] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector(&mut x_[x_off..x_off + x_len], Q15ONE, arch);
            }
            ch += 1;
            if ch >= channels {
                break;
            }
        }
        i += 1;
    }
}

impl Encoder {
    /// Chooses the spread of a frame from the peaks of its normalized bands in `x`.
    ///
    /// Upstream C: celt/bands.c:spreading_decision
    pub(crate) fn spreading_decision(
        &mut self,
        x: &[f32],
        tapset_choice: TapsetChoice,
        end: i32,
        m_blocks: i32,
        spread_weight: &[i32],
    ) -> Spread {
        let m = self.mode;
        let channels = self.stream_channels;
        let mut sum: i32 = 0;
        let mut nb_bands: i32 = 0;
        let ebands = &m.ebands;
        let mut hf_sum: i32 = 0;
        debug_assert!(end > 0);
        let n0 = m_blocks * m.short_mdct_size;
        if m_blocks * (i32::from(ebands[end as usize]) - i32::from(ebands[(end - 1) as usize])) <= 8
        {
            return Spread::None;
        }
        let mut ch = 0;
        loop {
            let mut i = 0;
            while i < end {
                let n = m_blocks
                    * (i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize]));
                if n > 8 {
                    let x_off = (m_blocks * i32::from(ebands[i as usize]) + ch * n0) as usize;
                    let mut tcount: [i32; 3] = [0, 0, 0];
                    let x_band = &x[x_off..x_off + n as usize];
                    for &xv in x_band {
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
                    if i > m.nb_ebands as i32 - 4 {
                        hf_sum = (hf_sum as u32)
                            .wrapping_add(udiv((32 * (tcount[1] + tcount[0])) as u32, n as u32))
                            as i32;
                    }
                    let tmp = i32::from(2 * tcount[2] >= n)
                        + i32::from(2 * tcount[1] >= n)
                        + i32::from(2 * tcount[0] >= n);
                    sum += tmp * spread_weight[i as usize];
                    nb_bands += spread_weight[i as usize];
                }
                i += 1;
            }
            ch += 1;
            if ch >= channels {
                break;
            }
        }
        if tapset_choice == TapsetChoice::Update {
            if hf_sum != 0 {
                hf_sum = udiv(
                    hf_sum as u32,
                    (channels * (4 - m.nb_ebands as i32 + end)) as u32,
                ) as i32;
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
