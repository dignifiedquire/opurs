//! Scaling, folding and stereo of the bands in fixed point.
// Upstream C: `celt/bands.c`

use core::{f32::consts::FRAC_1_SQRT_2, ops::Range};

use super::{
    DB_SHIFT, NORM_SHIFT, Q31ONE,
    math::{
        exp2, exp2_db, exp2_db_frac, gconst, ilog2, mult16_16_q14, mult16_16_q15, mult16_32_q15,
        mult32_32_q31, pshr32, qconst16, qconst32, rsqrt_norm, rsqrt_norm32, sqrt, vshr32,
    },
    tables::E_MEANS,
    vq::{inner_prod_norm_shift, renormalise_vector},
};
use crate::celt::{
    encoder::MAX_BANDS,
    math::{lcg_rand, udiv},
    mode::{BandRange, CustomMode},
};

/// Scales the normalized bands in `freq` by their energies, and clears the other bins.
///
/// This gives the spectrum of the signal for the inverse MDCT. `band_log_e`
/// has the log gain of each band, without its mean in [`E_MEANS`].
// Upstream C: celt/bands.c:denormalise_bands
pub fn denormalise_bands(
    m: &CustomMode,
    freq: &mut [i32],
    band_log_e: &[i32],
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
    if bands.start != 0 {
        freq[..first].fill(0);
    }
    let mut rest = &mut freq[first..end];
    for i in bands {
        let (band, next) = rest.split_at_mut(blocks * m.band_width(i) as usize);
        let lg = band_log_e[i] + (i32::from(E_MEANS[i]) << (DB_SHIFT - 4));
        // The shift is the integer part of the log energy, and the gain the fractional part.
        let (g, shift) = match 17 - (lg >> DB_SHIFT) {
            31.. => (0, 0),
            shift @ 0..31 => (exp2_db_frac(lg & ((1 << DB_SHIFT) - 1)) << 2, shift),
            // To avoid overflow, this caps the gain, which is equivalent to a cap of 18 on `lg`.
            // That happens only if the bitstream is already corrupted.
            ..0 => (Q31ONE, 0),
        };
        for f in band {
            *f = pshr32(mult32_32_q31(*f << (30 - NORM_SHIFT), g), shift);
        }
        rest = next;
    }
    freq[bound..].fill(0);
}

/// Prevents energy collapse for transients with multiple short MDCTs.
///
/// This fills the short blocks coded without pulses with noise.
/// `collapse_masks` has a bit for each block that has pulses. The noise stays
/// below the energy that the band had in the last two frames.
// Upstream C: celt/bands.c:anti_collapse
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub fn anti_collapse(
    range: &BandRange<'_>,
    x: &mut [i32],
    collapse_masks: &[u8],
    log_e: &[i32],
    prev1log_e: &[i32],
    prev2log_e: &[i32],
    pulses: &[i32; MAX_BANDS],
    mut seed: u32,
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
        let thresh = exp2(((depth << (10 - 3)) as i16).wrapping_neg()) >> 1;
        let thresh = mult16_32_q15(qconst16(0.5, 15), thresh.min(32767)) as i16;
        let t = (width << lm) as i32;
        let shift = ilog2(t) >> 1;
        let sqrt_1 = rsqrt_norm(t << ((7 - shift) << 1));
        for ch in 0..channels {
            let band = i + ch * nb_ebands;
            let (mut prev1, mut prev2) = (prev1log_e[band], prev2log_e[band]);
            if channels == 1 {
                prev1 = prev1.max(prev1log_e[i + nb_ebands]);
                prev2 = prev2.max(prev2log_e[i + nb_ebands]);
            }
            let ediff = (log_e[band] - prev1.min(prev2)).max(0);
            // Short blocks have another scale than long ones, so `r` has a factor of
            // `sqrt(1 << lm)`. Only frames of 10 and 20 ms have this noise.
            let mut r = if ediff < gconst(16.0) {
                2 * (exp2_db(-ediff) >> 1).min(16383)
            } else {
                0
            };
            if lm == 3 {
                r = mult16_16_q14(23170, r.min(23169) as i16);
            }
            r = r.min(i32::from(thresh)) >> 1;
            r = vshr32(mult16_16_q15(sqrt_1, r as i16), shift + 14 - NORM_SHIFT);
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
                renormalise_vector(coefs, Q31ONE);
            }
        }
    }
}

/// Fills a band without pulses with noise, and returns the next `seed`.
///
/// The noise has no certain norm, [`renormalise_vector`] sets it.
// Upstream C: celt/bands.c:quant_partition
#[inline]
#[must_use]
pub fn fill_noise(x: &mut [i32], mut seed: u32) -> u32 {
    for x in x {
        seed = lcg_rand(seed);
        *x = (seed.cast_signed() >> 20) << (NORM_SHIFT - 14);
    }
    seed
}

/// Fills a band without pulses with a lower band and some noise, and returns the next `seed`.
///
/// `lowband` has the format of [`scale_folding`].
// Upstream C: celt/bands.c:quant_partition
#[inline]
#[must_use]
pub fn fold(x: &mut [i32], lowband: &[i32], mut seed: u32) -> u32 {
    // About 48 dB below the RMS of `lowband`.
    const NOISE: i32 = qconst16(1.0 / 256.0, NORM_SHIFT as u32 - 4) as i32;
    let lowband = &lowband[..x.len()];
    for (x, &lowband) in x.iter_mut().zip(lowband) {
        seed = lcg_rand(seed);
        *x = lowband + if seed & 0x8000 != 0 { NOISE } else { -NOISE };
    }
    seed
}

/// Writes the normalized band `x` to `out` with an RMS of 1 in Q20, for [`fold`] in later bands.
// Upstream C: celt/bands.c:quant_band
#[inline]
pub fn scale_folding(out: &mut [i32], x: &[i32]) {
    let n = sqrt((x.len() as i32) << 22) as i16;
    let out = &mut out[..x.len()];
    for (out, &x) in out.iter_mut().zip(x) {
        *out = mult16_32_q15(n, x);
    }
}

/// Averages the folding data of both channels in `norm`.
// Upstream C: celt/bands.c:quant_all_bands
#[inline]
pub fn average_norms(norm: &mut [i32], norm2: &[i32]) {
    let norm2 = &norm2[..norm.len()];
    for (norm, &norm2) in norm.iter_mut().zip(norm2) {
        *norm = (*norm + norm2) >> 1;
    }
}

/// Replaces mid and side by left and right in a band with two bins.
///
/// `mid` and `side` are the gains in Q31. [`stereo_merge`] does this for the
/// other bands.
// Upstream C: celt/bands.c:quant_band_stereo
#[inline]
pub fn merge_pair(x: &mut [i32], y: &mut [i32], mid: i32, side: i32) {
    for (x, y) in x[..2].iter_mut().zip(&mut y[..2]) {
        let l = mult32_32_q31(mid, *x);
        let r = mult32_32_q31(side, *y);
        *x = l - r;
        *y = l + r;
    }
}

/// Replaces mid and side by left and right, with a norm of 1 each.
///
/// `mid` is the gain of the mid, in Q31. The one of the side is already
/// applied. The norms of `x` and `y` must be at most 1.5, or the energy of left
/// or right overflows.
// Upstream C: celt/bands.c:stereo_merge
pub fn stereo_merge(x: &mut [i32], y: &mut [i32], mid: i32) {
    const MIN_ENERGY: i32 = qconst32(6e-4f32 as f64, 28);
    let y = &mut y[..x.len()];
    // Compute the norm of X+Y and X-Y as |X|^2 + |Y|^2 +/- sum(xy)
    let xp = inner_prod_norm_shift(y, x);
    let side = inner_prod_norm_shift(y, y);
    // Compensating for the mid normalization
    let xp = mult32_32_q31(mid, xp);
    // The energies of left and right, in Q28.
    let el = (mult32_32_q31(mid, mid) >> 3) + side - 2 * xp;
    let er = (mult32_32_q31(mid, mid) >> 3) + side + 2 * xp;
    if er < MIN_ENERGY || el < MIN_ENERGY {
        y.copy_from_slice(x);
        return;
    }
    // Both are at least 8, so the limit of 7 in C has no effect.
    let kl = ilog2(el) >> 1;
    let kr = ilog2(er) >> 1;
    let lgain = rsqrt_norm32(vshr32(el, (kl << 1) - 29));
    let rgain = rsqrt_norm32(vshr32(er, (kr << 1) - 29));
    for (x, y) in x.iter_mut().zip(y) {
        let l = mult32_32_q31(mid, *x);
        let r = *y;
        *x = vshr32(mult32_32_q31(lgain, l - r), kl - 15);
        *y = vshr32(mult32_32_q31(rgain, l + r), kr - 15);
    }
}

/// Replaces each pair of bins `stride` apart by their sum and difference, over the root of 2.
// Upstream C: celt/bands.c:haar1
pub fn haar1(x: &mut [i32], stride: usize) {
    match stride {
        1 => haar1_stride::<1>(x),
        2 => haar1_stride::<2>(x),
        4 => haar1_stride::<4>(x),
        8 => haar1_stride::<8>(x),
        _ => {
            for pair in x.chunks_exact_mut(2 * stride) {
                let (first, second) = pair.split_at_mut(stride);
                haar1_pair(first, second);
            }
        }
    }
}

/// Runs `haar1` with a stride of `STRIDE`.
// A constant stride lets the loop vectorize.
fn haar1_stride<const STRIDE: usize>(x: &mut [i32]) {
    let (pairs, _) = x.as_chunks_mut::<STRIDE>().0.as_chunks_mut::<2>();
    for [first, second] in pairs {
        haar1_pair(first, second);
    }
}

#[inline(always)]
fn haar1_pair(first: &mut [i32], second: &mut [i32]) {
    const SCALE: i32 = qconst32(FRAC_1_SQRT_2 as f64, 31);
    for (a, b) in first.iter_mut().zip(second) {
        let tmp1 = mult32_32_q31(SCALE, *a);
        let tmp2 = mult32_32_q31(SCALE, *b);
        *a = tmp1 + tmp2;
        *b = tmp1 - tmp2;
    }
}
