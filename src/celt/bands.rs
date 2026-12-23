//! Band energy computation, normalization, and quantization.
//!
//! Upstream C: `celt/bands.c`

#[cfg(not(feature = "qext"))]
use core::marker::PhantomData;
use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

#[cfg(feature = "qext")]
use crate::celt::mathops::celt_cos_norm2;
#[cfg(feature = "qext")]
use crate::celt::modes::data_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::modes::data_96000::QEXT_PACKET_SIZE_CAP;
#[cfg(feature = "qext")]
use crate::celt::vq::{cubic_quant, cubic_unquant};
use crate::{
    arch::Arch,
    celt::{
        entcode::{BITRES, EcCtx, celt_sudiv, celt_udiv, ec_tell_frac},
        entdec::{ec_dec_bit_logp, ec_dec_bits, ec_dec_uint, ec_dec_update, ec_decode},
        entenc::{ec_enc_bit_logp, ec_enc_bits, ec_enc_uint, ec_encode},
        mathops::{celt_exp2, celt_rsqrt, celt_rsqrt_norm, celt_sqrt},
        modes::OpusCustomMode,
        pitch::{celt_inner_prod, dual_inner_prod},
        quant_bands::E_MEANS,
        rate::{QTHETA_OFFSET, QTHETA_OFFSET_TWOPHASE, bits2pulses, get_pulses, pulses2bits},
        vq::{
            PVQ_SCRATCH_LEN, PVQ_SEARCH_SCRATCH_LEN, alg_quant, alg_unquant, renormalise_vector,
            stereo_itheta,
        },
    },
    silk::fixed_point::EC_CLZ0,
};

const EPSILON: f32 = 1e-15f32;
const Q15ONE: f32 = 1.0f32;
const NORM_SCALING: f32 = 1.0f32;

pub(crate) const SPREAD_NONE: i32 = 0;
pub(crate) const SPREAD_LIGHT: i32 = 1;
pub const SPREAD_NORMAL: i32 = 2;
pub(crate) const SPREAD_AGGRESSIVE: i32 = 3;

/// Bins of the widest CELT band.
pub(crate) const MAX_BAND: usize = 176;
/// Folding values of two channels below the last band. The widest range is bands 100 to 230 of the
/// 96 kHz extension with QEXT, and bands 0 to 78 without it.
#[cfg(feature = "qext")]
const MAX_NORM: usize = 2 * 8 * 130;
#[cfg(not(feature = "qext"))]
const MAX_NORM: usize = 2 * 8 * 78;
/// Scratch values [`quant_all_bands`] needs.
pub(crate) const BAND_SCRATCH_LEN: usize = MAX_NORM + PVQ_SCRATCH_LEN + MAX_BAND;
/// Scratch values [`quant_all_bands`] needs to encode.
pub const BAND_ENCODE_SCRATCH_LEN: usize =
    BAND_SCRATCH_LEN + PVQ_SEARCH_SCRATCH_LEN + ThetaRdoScratch::LEN;

/// Band encoding/decoding context.
///
/// Upstream C: celt/bands.c:struct BandCtx
#[derive(derive_more::Debug)]
struct BandCtx<'a, 'b> {
    encode: i32,
    resynth: i32,
    m: &'a OpusCustomMode,
    i: i32,
    intensity: i32,
    spread: i32,
    tf_change: i32,
    remaining_bits: i32,
    #[debug(skip)]
    band_e: &'a [f32],
    seed: u32,
    arch: Arch,
    theta_round: i32,
    disable_inv: i32,
    avoid_split_noise: i32,
    /// Scratch for the pulses of a partition, or for reordering the bins of a band.
    #[debug(skip)]
    scratch: &'b mut [f32],
    /// Scratch for the PVQ searches, present only when encoding.
    #[debug(skip)]
    search_scratch: Option<&'b mut [f32]>,
    #[cfg(feature = "qext")]
    ext_ec: &'b mut EcCtx<'a>,
    #[cfg(feature = "qext")]
    extra_bits: i32,
    #[cfg(feature = "qext")]
    ext_total_bits: i32,
    #[cfg(feature = "qext")]
    extra_bands: bool,
    #[cfg(feature = "qext")]
    ext_b: i32,
    #[cfg(feature = "qext")]
    cap: &'b [i32],
    #[cfg(not(feature = "qext"))]
    _lifetime: PhantomData<&'b mut ()>,
}

#[derive(Copy, Clone, Debug)]
struct BandCtxSnapshot {
    encode: i32,
    resynth: i32,
    i: i32,
    intensity: i32,
    spread: i32,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    arch: Arch,
    theta_round: i32,
    disable_inv: i32,
    avoid_split_noise: i32,
    #[cfg(feature = "qext")]
    extra_bits: i32,
    #[cfg(feature = "qext")]
    ext_total_bits: i32,
    #[cfg(feature = "qext")]
    extra_bands: bool,
    #[cfg(feature = "qext")]
    ext_b: i32,
}

impl BandCtx<'_, '_> {
    #[inline]
    fn snapshot(&self) -> BandCtxSnapshot {
        BandCtxSnapshot {
            encode: self.encode,
            resynth: self.resynth,
            i: self.i,
            intensity: self.intensity,
            spread: self.spread,
            tf_change: self.tf_change,
            remaining_bits: self.remaining_bits,
            seed: self.seed,
            arch: self.arch,
            theta_round: self.theta_round,
            disable_inv: self.disable_inv,
            avoid_split_noise: self.avoid_split_noise,
            #[cfg(feature = "qext")]
            extra_bits: self.extra_bits,
            #[cfg(feature = "qext")]
            ext_total_bits: self.ext_total_bits,
            #[cfg(feature = "qext")]
            extra_bands: self.extra_bands,
            #[cfg(feature = "qext")]
            ext_b: self.ext_b,
        }
    }

    #[inline]
    fn restore(&mut self, snapshot: BandCtxSnapshot) {
        self.encode = snapshot.encode;
        self.resynth = snapshot.resynth;
        self.i = snapshot.i;
        self.intensity = snapshot.intensity;
        self.spread = snapshot.spread;
        self.tf_change = snapshot.tf_change;
        self.remaining_bits = snapshot.remaining_bits;
        self.seed = snapshot.seed;
        self.arch = snapshot.arch;
        self.theta_round = snapshot.theta_round;
        self.disable_inv = snapshot.disable_inv;
        self.avoid_split_noise = snapshot.avoid_split_noise;
        #[cfg(feature = "qext")]
        {
            self.extra_bits = snapshot.extra_bits;
            self.ext_total_bits = snapshot.ext_total_bits;
            self.extra_bands = snapshot.extra_bands;
            self.ext_b = snapshot.ext_b;
        }
    }
}

/// Upstream C: celt/bands.c:struct SplitCtx
#[derive(Copy, Clone, Debug)]
struct SplitCtx {
    inv: i32,
    imid: i32,
    iside: i32,
    delta: i32,
    itheta: i32,
    qalloc: i32,
    #[cfg(feature = "qext")]
    itheta_q30: i32,
}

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

/// Upstream C: celt/bands.c:celt_lcg_rand
#[inline]
#[must_use]
pub(crate) fn celt_lcg_rand(seed: u32) -> u32 {
    (1664525_u32).wrapping_mul(seed).wrapping_add(1013904223)
}

/// Upstream C: celt/bands.c:bitexact_cos
#[inline]
#[must_use]
pub fn bitexact_cos(x: i16) -> i16 {
    let tmp = (4096 + i32::from(x) * i32::from(x)) >> 13;
    let x2 = tmp as i16;
    let x2 = (32767 - i32::from(x2)
        + ((16384
            + i32::from(x2)
                * i32::from(
                    (-(7651)
                        + ((16384
                            + i32::from(x2)
                                * i32::from(
                                    (8277 + ((16384 + i32::from(-626_i16) * i32::from(x2)) >> 15))
                                        as i16,
                                ))
                            >> 15)) as i16,
                ))
            >> 15)) as i16;
    (1 + i32::from(x2)) as i16
}

/// Upstream C: celt/bands.c:bitexact_log2tan
#[must_use]
pub fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = EC_CLZ0 - (icos as u32).leading_zeros() as i32;
    let ls = EC_CLZ0 - (isin as u32).leading_zeros() as i32;
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    (ls - lc) * ((1) << 11)
        + ((16384
            + i32::from(isin as i16)
                * i32::from(
                    (((16384 + i32::from(isin as i16) * i32::from(-2597_i16)) >> 15) + 7932) as i16,
                ))
            >> 15)
        - ((16384
            + i32::from(icos as i16)
                * i32::from(
                    (((16384 + i32::from(icos as i16) * i32::from(-2597_i16)) >> 15) + 7932) as i16,
                ))
            >> 15)
}

/// Upstream C: celt/bands.c:compute_band_energies
pub(crate) fn compute_band_energies(
    m: &OpusCustomMode,
    x: &[f32],
    band_e: &mut [f32],
    end: i32,
    channels: i32,
    lm: i32,
    _arch: Arch,
) {
    let e_bands = &m.e_bands;
    let n = m.short_mdct_size << lm;
    let mut ch = 0;
    loop {
        let mut i = 0;
        while i < end {
            let band_off = (ch * n + (i32::from(e_bands[i as usize]) << lm)) as usize;
            let band_len = ((i32::from(e_bands[(i + 1) as usize]) - i32::from(e_bands[i as usize]))
                << lm) as usize;
            let sum = 1e-27f32
                + celt_inner_prod(
                    &x[band_off..band_off + band_len],
                    &x[band_off..band_off + band_len],
                    band_len,
                    _arch,
                );
            band_e[(i + ch * m.nb_ebands as i32) as usize] = celt_sqrt(sum);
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
    m: &OpusCustomMode,
    freq: &[f32],
    x: &mut [f32],
    band_e: &[f32],
    end: i32,
    channels: i32,
    m_blocks: i32,
) {
    let e_bands = &m.e_bands;
    let n = m_blocks * m.short_mdct_size;
    let mut ch = 0;
    loop {
        let mut i = 0;
        while i < end {
            let g = 1.0f32 / (1e-27f32 + band_e[(i + ch * m.nb_ebands as i32) as usize]);
            let band_start = (m_blocks * i32::from(e_bands[i as usize]) + ch * n) as usize;
            let band_end = (m_blocks * i32::from(e_bands[(i + 1) as usize]) + ch * n) as usize;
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
    m: &OpusCustomMode,
    freq: &mut [f32],
    band_log_e: &[f32],
    mut start: i32,
    mut end: i32,
    m_blocks: i32,
    downsample: i32,
    silence: i32,
) {
    let e_bands = &m.e_bands;
    let n = m_blocks * m.short_mdct_size;
    let mut bound = m_blocks * i32::from(e_bands[end as usize]);
    if downsample != 1 {
        bound = if bound < n / downsample {
            bound
        } else {
            n / downsample
        };
    }
    if silence != 0 {
        bound = 0;
        end = 0;
        start = end;
    }
    let start_bin = (m_blocks * i32::from(e_bands[start as usize])) as usize;
    if start != 0 {
        freq[..start_bin].fill(0.0);
    }
    let end_bin = (m_blocks * i32::from(e_bands[end as usize])) as usize;
    let freq_band = &mut freq[start_bin..end_bin];
    let mut off = 0usize;
    for i in start..end {
        let band_len = (m_blocks
            * (i32::from(e_bands[(i + 1) as usize]) - i32::from(e_bands[i as usize])))
            as usize;
        let lg = band_log_e[i as usize] + E_MEANS[i as usize];
        let g = celt_exp2(if 32.0 < lg { 32.0f32 } else { lg });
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
    m: &OpusCustomMode,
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
    encode: i32,
    arch: Arch,
) {
    let mut i = start;
    while i < end {
        let n0 = i32::from(m.e_bands[(i + 1) as usize]) - i32::from(m.e_bands[i as usize]);
        let depth = (celt_udiv(
            (1 + pulses[i as usize]) as u32,
            (i32::from(m.e_bands[(i + 1) as usize]) - i32::from(m.e_bands[i as usize])) as u32,
        ) >> lm) as i32;
        let thresh = 0.5f32 * celt_exp2(-0.125f32 * depth as f32);
        let sqrt_1 = celt_rsqrt((n0 << lm) as f32);
        let mut ch = 0;
        loop {
            let mut prev1 = prev1log_e[(ch * m.nb_ebands as i32 + i) as usize];
            let mut prev2 = prev2log_e[(ch * m.nb_ebands as i32 + i) as usize];
            if encode == 0 && channels == 1 {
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
            let mut r = 2.0f32 * celt_exp2(-ediff);
            if lm == 3 {
                r *= SQRT_2;
            }
            r = if thresh < r { thresh } else { r };
            r *= sqrt_1;
            let x_off = (ch * size + (i32::from(m.e_bands[i as usize]) << lm)) as usize;
            let x_len = (n0 << lm) as usize;
            let mut renormalize = 0;
            let x_sub = &mut x_[x_off..x_off + x_len];
            for k in 0..(1i32 << lm) {
                if i32::from(collapse_masks[(i * channels + ch) as usize]) & (1) << k == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x_sub[((j << lm) + k) as usize] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    renormalize = 1;
                }
            }
            if renormalize != 0 {
                renormalise_vector(&mut x_[x_off..x_off + x_len], n0 << lm, Q15ONE, arch);
            }
            ch += 1;
            if ch >= channels {
                break;
            }
        }
        i += 1;
    }
}

/// Upstream C: celt/bands.c:compute_channel_weights
fn compute_channel_weights(mut ex: f32, mut ey: f32, w: &mut [f32]) {
    let min_e = if ex < ey { ex } else { ey };
    ex += min_e / 3.0f32;
    ey += min_e / 3.0f32;
    w[0] = ex;
    w[1] = ey;
}

/// Upstream C: celt/bands.c:intensity_stereo
#[inline]
fn intensity_stereo(
    m: &OpusCustomMode,
    x: &mut [f32],
    y: &[f32],
    band_e: &[f32],
    band_id: i32,
    n: i32,
) {
    let i = band_id;
    let left = band_e[i as usize];
    let right = band_e[(i + m.nb_ebands as i32) as usize];
    let norm = EPSILON + celt_sqrt(1e-15f32 + left * left + right * right);
    let a1 = left / norm;
    let a2 = right / norm;
    for (xv, &r) in x[..n as usize].iter_mut().zip(&y[..n as usize]) {
        let l = *xv;
        *xv = a1 * l + a2 * r;
    }
}

/// Upstream C: celt/bands.c:stereo_split
#[inline]
fn stereo_split(x: &mut [f32], y: &mut [f32], n: i32) {
    for (xv, yv) in x[..n as usize].iter_mut().zip(y[..n as usize].iter_mut()) {
        let l = FRAC_1_SQRT_2 * *xv;
        let r = FRAC_1_SQRT_2 * *yv;
        *xv = l + r;
        *yv = r - l;
    }
}

/// Upstream C: celt/bands.c:stereo_merge
#[inline]
fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: i32, _arch: Arch) {
    let n = n as usize;
    let (xp, side) = dual_inner_prod(&y[..n], &x[..n], &y[..n], n, _arch);
    let xp = mid * xp;
    let mid2 = mid;
    let el = mid2 * mid2 + side - 2.0f32 * xp;
    let er = mid2 * mid2 + side + 2.0f32 * xp;
    if er < 6e-4f32 || el < 6e-4f32 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }
    let lgain = celt_rsqrt_norm(el);
    let rgain = celt_rsqrt_norm(er);
    for (xv, yv) in x[..n].iter_mut().zip(y[..n].iter_mut()) {
        let l = mid * *xv;
        let r = *yv;
        *xv = lgain * (l - r);
        *yv = rgain * (l + r);
    }
}

/// Upstream C: celt/bands.c:spreading_decision
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn spreading_decision(
    m: &OpusCustomMode,
    x: &[f32],
    average: &mut i32,
    last_decision: i32,
    hf_average: &mut i32,
    tapset_decision: &mut i32,
    update_hf: i32,
    end: i32,
    channels: i32,
    m_blocks: i32,
    spread_weight: &[i32],
) -> i32 {
    let mut sum: i32 = 0;
    let mut nb_bands: i32 = 0;
    let e_bands = &m.e_bands;
    let mut hf_sum: i32 = 0;
    debug_assert!(end > 0);
    let n0 = m_blocks * m.short_mdct_size;
    if m_blocks * (i32::from(e_bands[end as usize]) - i32::from(e_bands[(end - 1) as usize])) <= 8 {
        return SPREAD_NONE;
    }
    let mut ch = 0;
    loop {
        let mut i = 0;
        while i < end {
            let n =
                m_blocks * (i32::from(e_bands[(i + 1) as usize]) - i32::from(e_bands[i as usize]));
            if n > 8 {
                let x_off = (m_blocks * i32::from(e_bands[i as usize]) + ch * n0) as usize;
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
                        .wrapping_add(celt_udiv((32 * (tcount[1] + tcount[0])) as u32, n as u32))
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
    if update_hf != 0 {
        if hf_sum != 0 {
            hf_sum = celt_udiv(
                hf_sum as u32,
                (channels * (4 - m.nb_ebands as i32 + end)) as u32,
            ) as i32;
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        hf_sum = *hf_average;
        if *tapset_decision == 2 {
            hf_sum += 4;
        } else if *tapset_decision == 0 {
            hf_sum -= 4;
        }
        if hf_sum > 22 {
            *tapset_decision = 2;
        } else if hf_sum > 18 {
            *tapset_decision = 1;
        } else {
            *tapset_decision = 0;
        }
    }
    debug_assert!(nb_bands > 0);
    debug_assert!(sum >= 0);
    sum = celt_udiv((sum << 8) as u32, nb_bands as u32) as i32;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - last_decision) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        SPREAD_AGGRESSIVE
    } else if sum < 256 {
        SPREAD_NORMAL
    } else if sum < 384 {
        SPREAD_LIGHT
    } else {
        SPREAD_NONE
    }
}

const ORDERY_TABLE: [i32; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

/// Upstream C: celt/bands.c:deinterleave_hadamard
#[inline]
fn deinterleave_hadamard(x: &mut [f32], n0: i32, stride: i32, hadamard: i32, tmp: &mut [f32]) {
    let n = (n0 * stride) as usize;
    debug_assert!(stride > 0);
    let tmp = &mut tmp[..n];
    let x_in = &x[..n];
    if hadamard != 0 {
        let ordery = &ORDERY_TABLE[(stride - 2) as usize..];
        for i in 0..stride as usize {
            let dst_base = (ordery[i] * n0) as usize;
            for j in 0..n0 as usize {
                tmp[dst_base + j] = x_in[j * stride as usize + i];
            }
        }
    } else {
        for i in 0..stride as usize {
            let dst_base = i * n0 as usize;
            for j in 0..n0 as usize {
                tmp[dst_base + j] = x_in[j * stride as usize + i];
            }
        }
    }
    x[..n].copy_from_slice(tmp);
}

/// Upstream C: celt/bands.c:interleave_hadamard
#[inline]
fn interleave_hadamard(x: &mut [f32], n0: i32, stride: i32, hadamard: i32, tmp: &mut [f32]) {
    let n = (n0 * stride) as usize;
    let tmp = &mut tmp[..n];
    let x_in = &x[..n];
    if hadamard != 0 {
        let ordery = &ORDERY_TABLE[(stride - 2) as usize..];
        for i in 0..stride as usize {
            let src_base = (ordery[i] * n0) as usize;
            for j in 0..n0 as usize {
                tmp[j * stride as usize + i] = x_in[src_base + j];
            }
        }
    } else {
        for i in 0..stride as usize {
            let src_base = i * n0 as usize;
            for j in 0..n0 as usize {
                tmp[j * stride as usize + i] = x_in[src_base + j];
            }
        }
    }
    x[..n].copy_from_slice(tmp);
}

/// Upstream C: celt/bands.c:haar1
#[inline]
pub(crate) fn haar1(x: &mut [f32], n0: i32, stride: i32) {
    let x = &mut x[..n0 as usize * stride as usize];
    match stride {
        1 => haar1_stride::<1>(x),
        2 => haar1_stride::<2>(x),
        4 => haar1_stride::<4>(x),
        8 => haar1_stride::<8>(x),
        _ => {
            for pair in x.chunks_exact_mut(2 * stride as usize) {
                let (first, second) = pair.split_at_mut(stride as usize);
                haar1_pair(first, second);
            }
        }
    }
}

/// Runs `haar1` with a stride of `STRIDE`.
// A constant stride lets the loop vectorize.
fn haar1_stride<const STRIDE: usize>(x: &mut [f32]) {
    let (pairs, _) = x.as_chunks_mut::<STRIDE>().0.as_chunks_mut::<2>();
    for [first, second] in pairs {
        haar1_pair(first, second);
    }
}

#[inline(always)]
fn haar1_pair(first: &mut [f32], second: &mut [f32]) {
    for (a, b) in first.iter_mut().zip(second) {
        let tmp1 = FRAC_1_SQRT_2 * *a;
        let tmp2 = FRAC_1_SQRT_2 * *b;
        *a = tmp1 + tmp2;
        *b = tmp1 - tmp2;
    }
}

/// Upstream C: celt/bands.c:compute_qn
#[inline]
fn compute_qn(n: i32, b: i32, offset: i32, pulse_cap: i32, stereo: i32) -> i32 {
    const EXP2_TABLE8: [i16; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = 2 * n - 1;
    if stereo != 0 && n == 2 {
        n2 -= 1;
    }
    let mut qb = celt_sudiv(b + n2 * offset, n2);
    qb = if b - pulse_cap - ((4) << 3) < qb {
        b - pulse_cap - ((4) << 3)
    } else {
        qb
    };
    qb = if ((8) << 3) < qb { (8) << 3 } else { qb };
    let qn = if qb < (1) << BITRES >> 1 {
        1
    } else {
        let raw = i32::from(EXP2_TABLE8[(qb & 0x7) as usize]) >> (14 - (qb >> BITRES));
        ((raw + 1) >> 1) << 1
    };
    debug_assert!(qn <= 256);
    qn
}

///
/// Uses raw pointers internally for X/Y because the caller (`quant_partition`)
/// needs to split X at varying offsets and pass sub-slices. The pointer
/// arithmetic is confined to this function.
/// Upstream C: celt/bands.c:compute_theta
#[inline(never)]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn compute_theta(
    ctx: &mut BandCtx<'_, '_>,
    sctx: &mut SplitCtx,
    x: &mut [f32],
    y: &mut [f32],
    n: i32,
    b: &mut i32,
    blocks: i32,
    b0: i32,
    lm: i32,
    stereo: i32,
    fill: &mut i32,
    ec: &mut EcCtx<'_>,
) {
    let mut itheta: i32 = 0;
    #[cfg(feature = "qext")]
    let mut itheta_q30: i32;
    let mut imid: i32;
    let mut iside: i32;
    let mut inv: i32 = 0;
    let encode = ctx.encode;
    let m = ctx.m;
    let i = ctx.i;
    let intensity = ctx.intensity;
    let band_e = ctx.band_e;
    let pulse_cap = i32::from(m.log_n[i as usize]) + lm * ((1) << BITRES);
    let offset = (pulse_cap >> 1)
        - (if stereo != 0 && n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        });
    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);
    if stereo != 0 && i >= intensity {
        qn = 1;
    }
    if encode != 0 {
        #[cfg(feature = "qext")]
        {
            itheta_q30 = stereo_itheta(&x[..n as usize], &y[..n as usize], stereo, n, ctx.arch);
            itheta = itheta_q30 >> 16;
        }
        #[cfg(not(feature = "qext"))]
        {
            itheta = stereo_itheta(&x[..n as usize], &y[..n as usize], stereo, n, ctx.arch) >> 16;
        }
    } else {
        #[cfg(feature = "qext")]
        {
            itheta_q30 = itheta << 16;
        }
    }
    let tell = ec_tell_frac(ec) as i32;
    if qn != 1 {
        if encode != 0 {
            if stereo == 0 || ctx.theta_round == 0 {
                itheta = (itheta * qn + 8192) >> 14;
                if stereo == 0 && ctx.avoid_split_noise != 0 && itheta > 0 && itheta < qn {
                    let unquantized = celt_udiv((itheta * 16384) as u32, qn as u32) as i32;
                    imid = i32::from(bitexact_cos(unquantized as i16));
                    iside = i32::from(bitexact_cos((16384 - unquantized) as i16));
                    let delta = (16384
                        + i32::from(((n - 1) << 7) as i16)
                            * i32::from(bitexact_log2tan(iside, imid) as i16))
                        >> 15;
                    if delta > *b {
                        itheta = qn;
                    } else if delta < -*b {
                        itheta = 0;
                    }
                }
            } else {
                let bias: i32 = if itheta > 8192 {
                    32767 / qn
                } else {
                    -(32767) / qn
                };
                let down = if (qn - 1)
                    < (if 0 > (itheta * qn + bias) >> 14 {
                        0
                    } else {
                        (itheta * qn + bias) >> 14
                    }) {
                    qn - 1
                } else if 0 > (itheta * qn + bias) >> 14 {
                    0
                } else {
                    (itheta * qn + bias) >> 14
                };
                if ctx.theta_round < 0 {
                    itheta = down;
                } else {
                    itheta = down + 1;
                }
            }
        }
        if stereo != 0 && n > 2 {
            let p0: i32 = 3;
            let mut x = itheta;
            let x0 = qn / 2;
            let ft = p0 * (x0 + 1) + x0;
            if encode != 0 {
                ec_encode(
                    ec,
                    (if x <= x0 {
                        p0 * x
                    } else {
                        x - 1 - x0 + (x0 + 1) * p0
                    }) as u32,
                    (if x <= x0 {
                        p0 * (x + 1)
                    } else {
                        x - x0 + (x0 + 1) * p0
                    }) as u32,
                    ft as u32,
                );
            } else {
                let fs = ec_decode(ec, ft as u32) as i32;
                if fs < (x0 + 1) * p0 {
                    x = fs / p0;
                } else {
                    x = x0 + 1 + (fs - (x0 + 1) * p0);
                }
                ec_dec_update(
                    ec,
                    (if x <= x0 {
                        p0 * x
                    } else {
                        x - 1 - x0 + (x0 + 1) * p0
                    }) as u32,
                    (if x <= x0 {
                        p0 * (x + 1)
                    } else {
                        x - x0 + (x0 + 1) * p0
                    }) as u32,
                    ft as u32,
                );
                itheta = x;
            }
        } else if b0 > 1 || stereo != 0 {
            if encode != 0 {
                ec_enc_uint(ec, itheta as u32, (qn + 1) as u32);
            } else {
                itheta = ec_dec_uint(ec, (qn + 1) as u32) as i32;
            }
        } else {
            let fs_0: i32;
            let ft_0 = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            if encode != 0 {
                fs_0 = if itheta <= qn >> 1 {
                    itheta + 1
                } else {
                    qn + 1 - itheta
                };
                let fl = if itheta <= qn >> 1 {
                    (itheta * (itheta + 1)) >> 1
                } else {
                    ft_0 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
                };
                ec_encode(ec, fl as u32, (fl + fs_0) as u32, ft_0 as u32);
            } else {
                let fm = ec_decode(ec, ft_0 as u32) as i32;
                if fm < ((qn >> 1) * ((qn >> 1) + 1)) >> 1 {
                    itheta = (((8_u32).wrapping_mul(fm as u32).wrapping_add(1).isqrt())
                        .wrapping_sub(1)
                        >> 1) as i32;
                    fs_0 = itheta + 1;
                    let fl_0 = (itheta * (itheta + 1)) >> 1;
                    ec_dec_update(ec, fl_0 as u32, (fl_0 + fs_0) as u32, ft_0 as u32);
                } else {
                    itheta = (((2 * (qn + 1)) as u32).wrapping_sub(
                        (8_u32)
                            .wrapping_mul((ft_0 - fm - 1) as u32)
                            .wrapping_add(1)
                            .isqrt(),
                    ) >> 1) as i32;
                    fs_0 = qn + 1 - itheta;
                    let fl_0 = ft_0 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
                    ec_dec_update(ec, fl_0 as u32, (fl_0 + fs_0) as u32, ft_0 as u32);
                }
            }
        }
        debug_assert!(itheta >= 0);
        itheta = celt_udiv((itheta * 16384) as u32, qn as u32) as i32;
        #[cfg(feature = "qext")]
        {
            ctx.ext_b = ctx
                .ext_b
                .min(ctx.ext_total_bits - ec_tell_frac(&*ctx.ext_ec) as i32);
            if ctx.ext_b >= (2 * n) << BITRES
                && ctx.ext_total_bits - ec_tell_frac(&*ctx.ext_ec) as i32 - 1 > 2 << BITRES
            {
                let extra_bits = 12.min(2.max(celt_sudiv(ctx.ext_b, (2 * n - 1) << BITRES)));
                let ext_tell = ec_tell_frac(&*ctx.ext_ec) as i32;
                if encode != 0 {
                    itheta_q30 -= itheta << 16;
                    itheta_q30 =
                        ((i64::from(itheta_q30) * i64::from(qn) * i64::from((1 << extra_bits) - 1)
                            + (1i64 << 29))
                            >> 30) as i32;
                    itheta_q30 += (1 << (extra_bits - 1)) - 1;
                    itheta_q30 = 0.max(((1 << extra_bits) - 2).min(itheta_q30));
                    ec_enc_uint(
                        &mut *ctx.ext_ec,
                        itheta_q30 as u32,
                        ((1 << extra_bits) - 1) as u32,
                    );
                } else {
                    itheta_q30 =
                        ec_dec_uint(&mut *ctx.ext_ec, ((1 << extra_bits) - 1) as u32) as i32;
                }
                itheta_q30 -= (1 << (extra_bits - 1)) - 1;
                itheta_q30 = (itheta << 16)
                    + (i64::from(itheta_q30) * (1i64 << 30)
                        / (i64::from(qn) * i64::from((1 << extra_bits) - 1)))
                        as i32;
                // Hard bounds on itheta (can only trigger on corrupted bitstreams).
                itheta_q30 = 0.max(1073741824i32.min(itheta_q30));
                ctx.ext_b -= ec_tell_frac(&*ctx.ext_ec) as i32 - ext_tell;
            } else {
                itheta_q30 = itheta << 16;
            }
        }
        if encode != 0 && stereo != 0 {
            if itheta == 0 {
                intensity_stereo(m, x, y, band_e, i, n);
            } else {
                stereo_split(x, y, n);
            }
        }
    } else if stereo != 0 {
        if encode != 0 {
            inv = i32::from(itheta > 8192 && ctx.disable_inv == 0);
            if inv != 0 {
                for yv in &mut y[..n as usize] {
                    *yv = -*yv;
                }
            }
            intensity_stereo(m, x, y, band_e, i, n);
        }
        if *b > (2) << BITRES && ctx.remaining_bits > (2) << BITRES {
            if encode != 0 {
                ec_enc_bit_logp(ec, inv, 2);
            } else {
                inv = ec_dec_bit_logp(ec, 2);
            }
        } else {
            inv = 0;
        }
        if ctx.disable_inv != 0 {
            inv = 0;
        }
        itheta = 0;
        #[cfg(feature = "qext")]
        {
            itheta_q30 = 0;
        }
    }
    let qalloc = (ec_tell_frac(ec)).wrapping_sub(tell as u32) as i32;
    *b -= qalloc;
    if itheta == 0 {
        imid = 32767;
        iside = 0;
        *fill &= ((1) << blocks) - 1;
        sctx.delta = -(16384);
    } else if itheta == 16384 {
        imid = 0;
        iside = 32767;
        *fill &= (((1) << blocks) - 1) << blocks;
        sctx.delta = 16384;
    } else {
        imid = i32::from(bitexact_cos(itheta as i16));
        iside = i32::from(bitexact_cos((16384 - itheta) as i16));
        sctx.delta = (16384
            + i32::from(((n - 1) << 7) as i16) * i32::from(bitexact_log2tan(iside, imid) as i16))
            >> 15;
    }
    sctx.inv = inv;
    sctx.imid = imid;
    sctx.iside = iside;
    sctx.itheta = itheta;
    sctx.qalloc = qalloc;
    #[cfg(feature = "qext")]
    {
        sctx.itheta_q30 = itheta_q30;
    }
}

/// Upstream C: celt/bands.c:quant_band_n1
#[inline]
fn quant_band_n1(
    ctx: &mut BandCtx<'_, '_>,
    x: &mut [f32],
    y: Option<&mut [f32]>,
    mut _b: i32,
    lowband_out: Option<&mut [f32]>,
    ec: &mut EcCtx<'_>,
) -> u32 {
    let encode = ctx.encode;
    let _stereo = if y.is_some() { 1 } else { 0 };
    // c=0: process x
    {
        let mut sign: i32 = 0;
        if ctx.remaining_bits >= (1) << BITRES {
            if encode != 0 {
                sign = i32::from(x[0] < 0.0f32);
                ec_enc_bits(ec, sign as u32, 1);
            } else {
                sign = ec_dec_bits(ec, 1) as i32;
            }
            ctx.remaining_bits -= (1) << BITRES;
            _b -= (1) << BITRES;
        }
        if ctx.resynth != 0 {
            x[0] = if sign != 0 {
                -NORM_SCALING
            } else {
                NORM_SCALING
            };
        }
    }
    // c=1: process y (if stereo)
    if let Some(yv) = y {
        let mut sign: i32 = 0;
        if ctx.remaining_bits >= (1) << BITRES {
            if encode != 0 {
                sign = i32::from(yv[0] < 0.0f32);
                ec_enc_bits(ec, sign as u32, 1);
            } else {
                sign = ec_dec_bits(ec, 1) as i32;
            }
            ctx.remaining_bits -= (1) << BITRES;
            _b -= (1) << BITRES;
        }
        if ctx.resynth != 0 {
            yv[0] = if sign != 0 {
                -NORM_SCALING
            } else {
                NORM_SCALING
            };
        }
    }
    if let Some(lbo) = lowband_out {
        lbo[0] = x[0];
    }
    1
}

/// Upstream C: celt/bands.c:quant_partition
#[inline]
fn quant_partition(
    ctx: &mut BandCtx<'_, '_>,
    x: &mut [f32],
    mut n: i32,
    mut b: i32,
    mut blocks: i32,
    lowband: Option<&[f32]>,
    mut lm: i32,
    gain: f32,
    mut fill: i32,
    ec: &mut EcCtx<'_>,
) -> u32 {
    let b0 = blocks;
    let mut cm: u32;
    let m = ctx.m;
    let i = ctx.i;
    let spread = ctx.spread;
    let cache =
        &m.cache.bits[m.cache.index[((lm + 1) * m.nb_ebands as i32 + i) as usize] as usize..];
    if lm != -1 && b > i32::from(cache[cache[0] as usize]) + 12 && n > 2 {
        let mut sctx = SplitCtx {
            inv: 0,
            imid: 0,
            iside: 0,
            delta: 0,
            itheta: 0,
            qalloc: 0,
            #[cfg(feature = "qext")]
            itheta_q30: 0,
        };
        n >>= 1;
        let n_usize = n as usize;
        lm -= 1;
        if blocks == 1 {
            fill = fill & 1 | fill << 1;
        }
        blocks = (blocks + 1) >> 1;
        {
            let (x_lo, x_hi) = x.split_at_mut(n_usize);
            compute_theta(
                ctx,
                &mut sctx,
                x_lo,
                &mut x_hi[..n_usize],
                n,
                &mut b,
                blocks,
                b0,
                lm,
                0,
                &mut fill,
                ec,
            );
        }
        let imid = sctx.imid;
        let iside = sctx.iside;
        let mut delta = sctx.delta;
        let itheta = sctx.itheta;
        let qalloc = sctx.qalloc;
        #[cfg(feature = "qext")]
        let mid: f32;
        #[cfg(feature = "qext")]
        let side: f32;
        #[cfg(not(feature = "qext"))]
        let mid: f32;
        #[cfg(not(feature = "qext"))]
        let side: f32;
        #[cfg(feature = "qext")]
        {
            let _ = (imid, iside);
            mid = celt_cos_norm2(sctx.itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
            side = celt_cos_norm2(1.0f32 - sctx.itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
        }
        #[cfg(not(feature = "qext"))]
        {
            mid = 1.0f32 / 32768.0f32 * imid as f32;
            side = 1.0f32 / 32768.0f32 * iside as f32;
        }
        if b0 > 1 && itheta & 0x3fff != 0 {
            if itheta > 8192 {
                delta -= delta >> (4 - lm);
            } else {
                delta = if 0 < delta + (n << 3 >> (5 - lm)) {
                    0
                } else {
                    delta + (n << 3 >> (5 - lm))
                };
            }
        }
        let mut mbits = if 0
            > (if b < (b - delta) / 2 {
                b
            } else {
                (b - delta) / 2
            }) {
            0
        } else if b < (b - delta) / 2 {
            b
        } else {
            (b - delta) / 2
        };
        let mut sbits = b - mbits;
        ctx.remaining_bits -= qalloc;
        let next_lowband2 = lowband.map(|lb| &lb[n_usize..]);
        let mut rebalance = ctx.remaining_bits;
        #[cfg(feature = "qext")]
        let saved_ext_b = ctx.ext_b;
        #[cfg(feature = "qext")]
        {
            ctx.ext_b = saved_ext_b / 2;
        }
        if mbits >= sbits {
            {
                let (x_lo, x_hi) = x.split_at_mut(n_usize);
                cm = quant_partition(
                    ctx,
                    x_lo,
                    n,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    gain * mid,
                    fill,
                    ec,
                );
                rebalance = mbits - (rebalance - ctx.remaining_bits);
                if rebalance > (3) << BITRES && itheta != 0 {
                    sbits += rebalance - ((3) << BITRES);
                }
                #[cfg(feature = "qext")]
                {
                    ctx.ext_b = saved_ext_b / 2;
                }
                cm |= quant_partition(
                    ctx,
                    &mut x_hi[..n_usize],
                    n,
                    sbits,
                    blocks,
                    next_lowband2,
                    lm,
                    gain * side,
                    fill >> blocks,
                    ec,
                ) << (b0 >> 1);
            }
        } else {
            {
                let (x_lo, x_hi) = x.split_at_mut(n_usize);
                cm = quant_partition(
                    ctx,
                    &mut x_hi[..n_usize],
                    n,
                    sbits,
                    blocks,
                    next_lowband2,
                    lm,
                    gain * side,
                    fill >> blocks,
                    ec,
                ) << (b0 >> 1);
                rebalance = sbits - (rebalance - ctx.remaining_bits);
                if rebalance > (3) << BITRES && itheta != 16384 {
                    mbits += rebalance - ((3) << BITRES);
                }
                #[cfg(feature = "qext")]
                {
                    ctx.ext_b = saved_ext_b / 2;
                }
                cm |= quant_partition(
                    ctx,
                    x_lo,
                    n,
                    mbits,
                    blocks,
                    lowband,
                    lm,
                    gain * mid,
                    fill,
                    ec,
                );
            }
        }
    } else {
        #[cfg(feature = "qext")]
        let extra_bits: i32;
        #[cfg(feature = "qext")]
        {
            let mut eb = (ctx.ext_b / (n - 1)) >> BITRES;
            let ext_remaining_bits = ctx.ext_total_bits - ec_tell_frac(&*ctx.ext_ec) as i32;
            if ext_remaining_bits < ((eb + 1) * (n - 1) + n) << BITRES {
                eb = ((ext_remaining_bits - (n << BITRES)) / (n - 1)) >> BITRES;
                eb = 0.max(eb - 1);
            }
            extra_bits = 12.min(eb);
        }
        let q = {
            let mut q = bits2pulses(m, i, lm, b);
            let mut curr_bits = pulses2bits(m, i, lm, q);
            ctx.remaining_bits -= curr_bits;
            while ctx.remaining_bits < 0 && q > 0 {
                ctx.remaining_bits += curr_bits;
                q -= 1;
                curr_bits = pulses2bits(m, i, lm, q);
                ctx.remaining_bits -= curr_bits;
            }
            q
        };
        if q != 0 {
            let k = get_pulses(q);
            if let Some(search) = &mut ctx.search_scratch {
                cm = alg_quant(
                    &mut x[..n as usize],
                    bytemuck::cast_slice_mut(ctx.scratch),
                    search,
                    n,
                    k,
                    spread,
                    blocks,
                    ec,
                    gain,
                    ctx.resynth,
                    ctx.arch,
                    #[cfg(feature = "qext")]
                    &mut *ctx.ext_ec,
                    #[cfg(feature = "qext")]
                    extra_bits,
                );
            } else {
                cm = alg_unquant(
                    &mut x[..n as usize],
                    bytemuck::cast_slice_mut(ctx.scratch),
                    n,
                    k,
                    spread,
                    blocks,
                    ec,
                    gain,
                    #[cfg(feature = "qext")]
                    &mut *ctx.ext_ec,
                    #[cfg(feature = "qext")]
                    extra_bits,
                );
            }
        } else {
            #[cfg(feature = "qext")]
            if ctx.ext_b > (2 * n) << BITRES {
                // No pulses but have extension bits: use cubic quantization.
                let mut eb = (ctx.ext_b / (n - 1)) >> BITRES;
                let ext_remaining_bits = ctx.ext_total_bits - ec_tell_frac(&*ctx.ext_ec) as i32;
                if ext_remaining_bits < ((eb + 1) * (n - 1) + n) << BITRES {
                    eb = ((ext_remaining_bits - (n << BITRES)) / (n - 1)) >> BITRES;
                    eb = 0.max(eb - 1);
                }
                let cubic_bits = 14.min(eb);
                if ctx.encode != 0 {
                    cm = cubic_quant(
                        &mut x[..n as usize],
                        n,
                        cubic_bits,
                        blocks,
                        &mut *ctx.ext_ec,
                        gain,
                        ctx.resynth,
                    );
                } else {
                    cm = cubic_unquant(
                        &mut x[..n as usize],
                        n,
                        cubic_bits,
                        blocks,
                        &mut *ctx.ext_ec,
                        gain,
                    );
                }
            } else {
                cm = 0;
                if ctx.resynth != 0 {
                    let cm_mask = (((1_u64) << blocks) as u32).wrapping_sub(1);
                    fill = (fill as u32 & cm_mask) as i32;
                    if fill == 0 {
                        x[..n as usize].fill(0.0);
                    } else {
                        let n_usize = n as usize;
                        if let Some(lb) = lowband {
                            for (x, &l) in x[..n_usize].iter_mut().zip(&lb[..n_usize]) {
                                let mut tmp = 1.0f32 / 256.0f32;
                                ctx.seed = celt_lcg_rand(ctx.seed);
                                tmp = if ctx.seed & 0x8000 != 0 { tmp } else { -tmp };
                                *x = l + tmp;
                            }
                            cm = fill as u32;
                        } else {
                            for x in &mut x[..n_usize] {
                                ctx.seed = celt_lcg_rand(ctx.seed);
                                *x = (ctx.seed as i32 >> 20) as f32;
                            }
                            cm = cm_mask;
                        }
                        renormalise_vector(&mut x[..n_usize], n, gain, ctx.arch);
                    }
                }
            }
            #[cfg(not(feature = "qext"))]
            {
                cm = 0;
                if ctx.resynth != 0 {
                    let cm_mask = (((1_u64) << blocks) as u32).wrapping_sub(1);
                    fill = (fill as u32 & cm_mask) as i32;
                    let n_usize = n as usize;
                    if fill == 0 {
                        x[..n_usize].fill(0.0);
                    } else {
                        if let Some(lb) = lowband {
                            for (x, &l) in x[..n_usize].iter_mut().zip(&lb[..n_usize]) {
                                let mut tmp = 1.0f32 / 256.0f32;
                                ctx.seed = celt_lcg_rand(ctx.seed);
                                tmp = if ctx.seed & 0x8000 != 0 { tmp } else { -tmp };
                                *x = l + tmp;
                            }
                            cm = fill as u32;
                        } else {
                            for x in &mut x[..n_usize] {
                                ctx.seed = celt_lcg_rand(ctx.seed);
                                *x = (ctx.seed as i32 >> 20) as f32;
                            }
                            cm = cm_mask;
                        }
                        renormalise_vector(&mut x[..n_usize], n, gain, ctx.arch);
                    }
                }
            }
        }
    }
    cm
}

///
/// Alternative quantization path for QEXT at very high bitrates.
/// Uses cubic quantization instead of PVQ.
/// Upstream C: celt/bands.c:cubic_quant_partition
#[cfg(feature = "qext")]
fn cubic_quant_partition(
    ctx: &mut BandCtx<'_, '_>,
    x: &mut [f32],
    mut n: i32,
    mut b: i32,
    blocks: i32,
    ec: &mut EcCtx<'_>,
    mut lm: i32,
    gain: f32,
    resynth: i32,
    encode: i32,
) -> u32 {
    debug_assert!(lm >= 0);
    ctx.remaining_bits = ec.storage as i32 * 8 * 8 - ec_tell_frac(ec) as i32;
    b = b.min(ctx.remaining_bits);
    if lm == 0 || b <= (2 * n) << BITRES {
        b = (b + ((n - 1) << BITRES) / 2).min(ctx.remaining_bits);
        // Resolution left after coding the cube face
        let res =
            ((b - (1 << BITRES) - i32::from(ctx.m.log_n[ctx.i as usize]) - (lm << BITRES) - 1)
                / (n - 1))
                >> BITRES;
        let res = 14.min(0.max(res));
        let ret = if encode != 0 {
            cubic_quant(x, n, res, blocks, ec, gain, resynth)
        } else {
            cubic_unquant(x, n, res, blocks, ec, gain)
        };
        ctx.remaining_bits = ec.storage as i32 * 8 * 8 - ec_tell_frac(ec) as i32;
        ret
    } else {
        let n0 = n;
        n >>= 1;
        let n_usize = n as usize;
        lm -= 1;
        let b_new = (blocks + 1) >> 1;
        // Allocate bits for theta (1-16 bits)
        let theta_res = 16.min((b >> BITRES) / (n0 - 1) + 1);
        let qtheta = if encode != 0 {
            let (x_lo, x_hi) = x.split_at_mut(n_usize);
            let raw_itheta = stereo_itheta(&x_lo[..n_usize], &x_hi[..n_usize], 0, n, ctx.arch);
            let q = (raw_itheta + (1 << (29 - theta_res))) >> (30 - theta_res);
            ec_enc_uint(ec, q as u32, ((1 << theta_res) + 1) as u32);
            q
        } else {
            ec_dec_uint(ec, ((1 << theta_res) + 1) as u32) as i32
        };
        let itheta_q30 = qtheta << (30 - theta_res);
        b -= theta_res << BITRES;
        let delta = ((n0 - 1) * 23 * ((itheta_q30 >> 16) - 8192)) >> (17 - BITRES);
        let g1 = celt_cos_norm2(itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
        let g2 = celt_cos_norm2(1.0f32 - itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
        let (b1, b2);
        if itheta_q30 == 0 {
            b1 = b;
            b2 = 0;
        } else if itheta_q30 == 1073741824 {
            b1 = 0;
            b2 = b;
        } else {
            b1 = b.min(0.max((b - delta) / 2));
            b2 = b - b1;
        }
        let (x_lo, x_hi) = x.split_at_mut(n_usize);
        let mut cm =
            cubic_quant_partition(ctx, x_lo, n, b1, b_new, ec, lm, gain * g1, resynth, encode);
        cm |= cubic_quant_partition(
            ctx,
            &mut x_hi[..n_usize],
            n,
            b2,
            b_new,
            ec,
            lm,
            gain * g2,
            resynth,
            encode,
        );
        cm
    }
}

/// Upstream C: celt/bands.c:quant_band
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn quant_band(
    ctx: &mut BandCtx<'_, '_>,
    x: &mut [f32],
    n: i32,
    b: i32,
    mut blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    gain: f32,
    lowband_scratch: Option<&mut [f32]>,
    mut fill: i32,
    ec: &mut EcCtx<'_>,
) -> u32 {
    let n0 = n;
    let mut n_b = n;

    let mut b0 = blocks;
    let mut time_divide: i32 = 0;
    let mut recombine: i32 = 0;
    let long_blocks = i32::from(b0 == 1);
    let mut cm: u32;
    let encode = ctx.encode;
    let mut tf_change = ctx.tf_change;
    n_b = celt_udiv(n_b as u32, blocks as u32) as i32;
    if n == 1 {
        let y_opt: Option<&mut [f32]> = None;
        return quant_band_n1(ctx, &mut x[..1], y_opt, b, lowband_out, ec);
    }
    if tf_change > 0 {
        recombine = tf_change;
    }
    // If we need to transform lowband, copy it into scratch first.
    // After this, `lb_work` is the working lowband buffer (either scratch with
    // copied data, or original lowband, or None).
    let transforms_lowband = recombine != 0 || n_b & 1 == 0 && tf_change < 0 || b0 > 1;
    let mut lb_work: Option<&mut [f32]> = match (lowband, lowband_scratch) {
        (Some(lb), Some(scratch)) if transforms_lowband => {
            scratch[..n as usize].copy_from_slice(&lb[..n as usize]);
            Some(scratch)
        }
        (lowband, _) => lowband,
    };

    const BIT_INTERLEAVE_TABLE: [u8; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];

    let mut k = 0;
    while k < recombine {
        if encode != 0 {
            haar1(&mut x[..n as usize], n >> k, (1) << k);
        }
        if let Some(ref mut lb) = lb_work {
            haar1(&mut lb[..n as usize], n >> k, (1) << k);
        }
        fill = i32::from(BIT_INTERLEAVE_TABLE[(fill & 0xf) as usize])
            | i32::from(BIT_INTERLEAVE_TABLE[(fill >> 4) as usize]) << 2;
        k += 1;
    }
    blocks >>= recombine;
    n_b <<= recombine;
    while n_b & 1 == 0 && tf_change < 0 {
        if encode != 0 {
            haar1(&mut x[..n as usize], n_b, blocks);
        }
        if let Some(ref mut lb) = lb_work {
            haar1(&mut lb[..n as usize], n_b, blocks);
        }
        fill |= fill << blocks;
        blocks <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change += 1;
    }
    b0 = blocks;
    let n_b0: i32 = n_b;
    if b0 > 1 {
        if encode != 0 {
            deinterleave_hadamard(
                &mut x[..n as usize],
                n_b >> recombine,
                b0 << recombine,
                long_blocks,
                ctx.scratch,
            );
        }
        if let Some(ref mut lb) = lb_work {
            deinterleave_hadamard(
                &mut lb[..n as usize],
                n_b >> recombine,
                b0 << recombine,
                long_blocks,
                ctx.scratch,
            );
        }
    }
    // Pass lowband as read-only to quant_partition
    let lb_ref: Option<&[f32]> = lb_work.as_deref();
    #[cfg(feature = "qext")]
    {
        if ctx.extra_bands
            && b > ((3 * n) << BITRES) + (i32::from(ctx.m.log_n[ctx.i as usize]) + 8 + 8 * lm)
        {
            cm = cubic_quant_partition(ctx, x, n, b, blocks, ec, lm, gain, ctx.resynth, ctx.encode);
        } else {
            cm = quant_partition(ctx, x, n, b, blocks, lb_ref, lm, gain, fill, ec);
        }
    }
    #[cfg(not(feature = "qext"))]
    {
        cm = quant_partition(ctx, x, n, b, blocks, lb_ref, lm, gain, fill, ec);
    }
    if ctx.resynth != 0 {
        if b0 > 1 {
            interleave_hadamard(
                &mut x[..n as usize],
                n_b >> recombine,
                b0 << recombine,
                long_blocks,
                ctx.scratch,
            );
        }
        n_b = n_b0;
        blocks = b0;
        k = 0;
        while k < time_divide {
            blocks >>= 1;
            n_b <<= 1;
            cm |= cm >> blocks;
            haar1(&mut x[..n as usize], n_b, blocks);
            k += 1;
        }

        const BIT_DEINTERLEAVE_TABLE: [u8; 16] = [
            0, 0x3, 0xc, 0xf, 0x30, 0x33, 0x3c, 0x3f, 0xc0, 0xc3, 0xcc, 0xcf, 0xf0, 0xf3, 0xfc,
            0xff,
        ];

        k = 0;
        while k < recombine {
            cm = u32::from(BIT_DEINTERLEAVE_TABLE[cm as usize]);
            haar1(&mut x[..n as usize], n0 >> k, (1) << k);
            k += 1;
        }
        blocks <<= recombine;
        if let Some(lbo) = lowband_out {
            let n = celt_sqrt(n0 as f32);
            for j in 0..n0 as usize {
                lbo[j] = n * x[j];
            }
        }
        cm &= (((1) << blocks) - 1) as u32;
    }
    cm
}

/// Upstream C: celt/bands.c:quant_band_stereo
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn quant_band_stereo(
    ctx: &mut BandCtx<'_, '_>,
    x: &mut [f32],
    y: &mut [f32],
    n: i32,
    mut b: i32,
    blocks: i32,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    lowband_scratch: Option<&mut [f32]>,
    mut fill: i32,
    ec: &mut EcCtx<'_>,
) -> u32 {
    let mut cm: u32;
    let mut mbits: i32;
    let mut sbits: i32;

    let mut sctx = SplitCtx {
        inv: 0,
        imid: 0,
        iside: 0,
        delta: 0,
        itheta: 0,
        qalloc: 0,
        #[cfg(feature = "qext")]
        itheta_q30: 0,
    };
    let orig_fill = fill;
    let encode = ctx.encode;
    if n == 1 {
        return quant_band_n1(ctx, &mut x[..1], Some(&mut y[..1]), b, lowband_out, ec);
    }
    // When one stereo channel has near-zero energy, copy the other channel's data
    // to avoid numerical issues in the stereo angle computation.
    const MIN_STEREO_ENERGY: f32 = 1e-10f32;
    if encode != 0 {
        let e_left = ctx.band_e[ctx.i as usize];
        let e_right = ctx.band_e[(ctx.m.nb_ebands as i32 + ctx.i) as usize];
        if e_left < MIN_STEREO_ENERGY || e_right < MIN_STEREO_ENERGY {
            if e_left > e_right {
                y[..n as usize].copy_from_slice(&x[..n as usize]);
            } else {
                x[..n as usize].copy_from_slice(&y[..n as usize]);
            }
        }
    }
    compute_theta(
        ctx,
        &mut sctx,
        &mut x[..n as usize],
        &mut y[..n as usize],
        n,
        &mut b,
        blocks,
        blocks,
        lm,
        1,
        &mut fill,
        ec,
    );
    let inv: i32 = sctx.inv;
    let imid: i32 = sctx.imid;
    let iside: i32 = sctx.iside;
    let delta: i32 = sctx.delta;
    let itheta: i32 = sctx.itheta;
    let qalloc: i32 = sctx.qalloc;
    #[cfg(feature = "qext")]
    let mid: f32;
    #[cfg(feature = "qext")]
    let side: f32;
    #[cfg(not(feature = "qext"))]
    let mid: f32;
    #[cfg(not(feature = "qext"))]
    let side: f32;
    #[cfg(feature = "qext")]
    {
        let _ = (imid, iside);
        mid = celt_cos_norm2(sctx.itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
        side = celt_cos_norm2(1.0f32 - sctx.itheta_q30 as f32 * (1.0f32 / (1i32 << 30) as f32));
    }
    #[cfg(not(feature = "qext"))]
    {
        mid = 1.0f32 / 32768.0f32 * imid as f32;
        side = 1.0f32 / 32768.0f32 * iside as f32;
    }
    if n == 2 {
        let mut sign: i32 = 0;
        mbits = b;
        sbits = 0;
        if itheta != 0 && itheta != 16384 {
            sbits = (1) << BITRES;
        }
        mbits -= sbits;
        let c = i32::from(itheta > 8192);
        ctx.remaining_bits -= qalloc + sbits;
        // When c != 0, x2=y,y2=x; otherwise x2=x,y2=y.
        // We work with (x,y) directly and swap logic as needed.
        if sbits != 0 {
            if encode != 0 {
                sign = if c != 0 {
                    i32::from(y[0] * x[1] - y[1] * x[0] < 0.0f32)
                } else {
                    i32::from(x[0] * y[1] - x[1] * y[0] < 0.0f32)
                };
                ec_enc_bits(ec, sign as u32, 1);
            } else {
                sign = ec_dec_bits(ec, 1) as i32;
            }
        }
        sign = 1 - 2 * sign;
        // quant_band on x2 (the "primary" channel for this theta)
        if c != 0 {
            cm = quant_band(
                ctx,
                y,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                Q15ONE,
                lowband_scratch,
                orig_fill,
                ec,
            );
            // y2=x: x[0] = -sign * y[1], x[1] = sign * y[0]
            x[0] = -sign as f32 * y[1];
            x[1] = sign as f32 * y[0];
        } else {
            cm = quant_band(
                ctx,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                Q15ONE,
                lowband_scratch,
                orig_fill,
                ec,
            );
            // y2=y: y[0] = -sign * x[1], y[1] = sign * x[0]
            y[0] = -sign as f32 * x[1];
            y[1] = sign as f32 * x[0];
        }
        if ctx.resynth != 0 {
            x[0] *= mid;
            x[1] *= mid;
            y[0] *= side;
            y[1] *= side;
            let tmp0 = x[0];
            x[0] = tmp0 - y[0];
            y[0] += tmp0;
            let tmp1 = x[1];
            x[1] = tmp1 - y[1];
            y[1] += tmp1;
        }
    } else {
        mbits = if 0
            > (if b < (b - delta) / 2 {
                b
            } else {
                (b - delta) / 2
            }) {
            0
        } else if b < (b - delta) / 2 {
            b
        } else {
            (b - delta) / 2
        };
        sbits = b - mbits;
        ctx.remaining_bits -= qalloc;
        let mut rebalance = ctx.remaining_bits;
        #[cfg(feature = "qext")]
        let saved_ext_b = ctx.ext_b;
        if mbits >= sbits {
            #[cfg(feature = "qext")]
            let qext_extra = {
                let mut qext_extra = 0i32;
                if saved_ext_b != 0 {
                    debug_assert!(ctx.i >= 0);
                    if let Some(&cap_val) = ctx.cap.get(ctx.i as usize) {
                        qext_extra = 0.max((saved_ext_b / 2).min(mbits - cap_val / 2));
                    }
                }
                qext_extra
            };
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = saved_ext_b / 2 + qext_extra;
            }
            cm = quant_band(
                ctx,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                Q15ONE,
                lowband_scratch,
                fill,
                ec,
            );
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > (3) << BITRES && itheta != 0 {
                sbits += rebalance - ((3) << BITRES);
            }
            #[cfg(feature = "qext")]
            if ctx.extra_bands {
                sbits = sbits.min(ctx.remaining_bits);
            }
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = saved_ext_b / 2 - qext_extra;
            }
            cm |= quant_band(
                ctx,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                side,
                None,
                fill >> blocks,
                ec,
            );
        } else {
            #[cfg(feature = "qext")]
            let qext_extra = {
                let mut qext_extra = 0i32;
                if saved_ext_b != 0 {
                    debug_assert!(ctx.i >= 0);
                    if let Some(&cap_val) = ctx.cap.get(ctx.i as usize) {
                        qext_extra = 0.max((saved_ext_b / 2).min(sbits - cap_val / 2));
                    }
                }
                qext_extra
            };
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = saved_ext_b / 2 + qext_extra;
            }
            cm = quant_band(
                ctx,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                side,
                None,
                fill >> blocks,
                ec,
            );
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > (3) << BITRES && itheta != 16384 {
                mbits += rebalance - ((3) << BITRES);
            }
            #[cfg(feature = "qext")]
            {
                if ctx.extra_bands {
                    mbits = mbits.min(ctx.remaining_bits);
                }
                ctx.ext_b = saved_ext_b / 2 - qext_extra;
            }
            cm |= quant_band(
                ctx,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                Q15ONE,
                lowband_scratch,
                fill,
                ec,
            );
        }
    }
    if ctx.resynth != 0 {
        if n != 2 {
            stereo_merge(&mut x[..n as usize], &mut y[..n as usize], mid, n, ctx.arch);
        }
        if inv != 0 {
            for y in y[..n as usize].iter_mut() {
                *y = -*y;
            }
        }
    }
    cm
}

/// Upstream C: celt/bands.c:special_hybrid_folding
#[inline]
fn special_hybrid_folding(
    m: &OpusCustomMode,
    norm: &mut [f32],
    norm2: &mut [f32],
    start: i32,
    m_stride: i32,
    dual_stereo: i32,
) {
    let e_bands = &m.e_bands;
    let n1 = (m_stride
        * (i32::from(e_bands[(start + 1) as usize]) - i32::from(e_bands[start as usize])))
        as usize;
    let n2 = (m_stride
        * (i32::from(e_bands[(start + 2) as usize]) - i32::from(e_bands[(start + 1) as usize])))
        as usize;
    norm.copy_within(2 * n1 - n2..n1, n1);
    if dual_stereo != 0 {
        norm2.copy_within(2 * n1 - n2..n1, n1);
    }
}

/// Copies of a band, kept while the encoder tries both roundings of theta.
#[derive(derive_more::Debug)]
struct ThetaRdoScratch<'a> {
    #[debug(skip)]
    x: &'a mut [f32],
    #[debug(skip)]
    y: &'a mut [f32],
    #[debug(skip)]
    x2: &'a mut [f32],
    #[debug(skip)]
    y2: &'a mut [f32],
    #[debug(skip)]
    norm2: &'a mut [f32],
    #[debug(skip)]
    bytes: &'a mut [u8],
    #[cfg(feature = "qext")]
    #[debug(skip)]
    ext_bytes: &'a mut [u8],
}

impl<'a> ThetaRdoScratch<'a> {
    /// The floats that hold the packet bytes, at most 1275 of them.
    const BYTES_LEN: usize = 1275usize.div_ceil(4);
    #[cfg(feature = "qext")]
    const EXT_BYTES_LEN: usize = (QEXT_PACKET_SIZE_CAP as usize).div_ceil(4);
    #[cfg(not(feature = "qext"))]
    const EXT_BYTES_LEN: usize = 0;
    const LEN: usize = 5 * MAX_BAND + Self::BYTES_LEN + Self::EXT_BYTES_LEN;

    fn new(scratch: &'a mut [f32]) -> Self {
        let (x, scratch) = scratch.split_at_mut(MAX_BAND);
        let (y, scratch) = scratch.split_at_mut(MAX_BAND);
        let (x2, scratch) = scratch.split_at_mut(MAX_BAND);
        let (y2, scratch) = scratch.split_at_mut(MAX_BAND);
        let (norm2, scratch) = scratch.split_at_mut(MAX_BAND);
        let (bytes, _ext_bytes) = scratch.split_at_mut(Self::BYTES_LEN);
        Self {
            x,
            y,
            x2,
            y2,
            norm2,
            bytes: bytemuck::cast_slice_mut(bytes),
            #[cfg(feature = "qext")]
            ext_bytes: bytemuck::cast_slice_mut(_ext_bytes),
        }
    }
}

/// Borrows a band's lowband, transform scratch and output from `norm` and `scratch`.
fn split_norm<'a>(
    norm: &'a mut [f32],
    scratch: &'a mut [f32],
    lowband: Option<usize>,
    out: usize,
    n: usize,
) -> (Option<&'a mut [f32]>, Option<&'a mut [f32]>, &'a mut [f32]) {
    match lowband {
        // The second band of a hybrid frame can overwrite its own lowband, so it reads a copy. The
        // copy is free to transform in place, and needs no scratch.
        Some(start) if start + n > out => {
            let lowband = &mut scratch[..n];
            lowband.copy_from_slice(&norm[start..start + n]);
            (Some(lowband), None, &mut norm[out..])
        }
        Some(start) => {
            let (lowbands, out) = norm.split_at_mut(out);
            (Some(&mut lowbands[start..start + n]), Some(scratch), out)
        }
        None => (None, Some(scratch), &mut norm[out..]),
    }
}

/// Codes the residual of every band.
///
/// `scratch` holds at least [`BAND_SCRATCH_LEN`] values, or [`BAND_ENCODE_SCRATCH_LEN`] to encode,
/// and its contents never affect the result.
///
/// Upstream C: celt/bands.c:quant_all_bands
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub fn quant_all_bands<'a>(
    encode: i32,
    m: &'a OpusCustomMode,
    start: i32,
    end: i32,
    x_: &mut [f32],
    mut y_: Option<&mut [f32]>,
    collapse_masks: &mut [u8],
    band_e: &'a [f32],
    pulses: &mut [i32],
    short_blocks: i32,
    spread: i32,
    mut dual_stereo: i32,
    intensity: i32,
    tf_res: &mut [i32],
    total_bits: i32,
    mut balance: i32,
    ec: &mut EcCtx<'_>,
    lm: i32,
    coded_bands: i32,
    seed: &mut u32,
    complexity: i32,
    arch: Arch,
    disable_inv: i32,
    scratch: &mut [f32],
    #[cfg(feature = "qext")] ext_ec: &mut EcCtx<'a>,
    #[cfg(feature = "qext")] extra_pulses: &[i32],
    #[cfg(feature = "qext")] ext_total_bits: i32,
    #[cfg(feature = "qext")] cap: &[i32],
) {
    debug_assert!(
        end <= m.nb_ebands as i32,
        "quant_all_bands: end {} > nb_ebands {}",
        end,
        m.nb_ebands
    );

    let channels = if y_.is_some() { 2 } else { 1 };
    // Slices of the exact length let the compiler drop the bounds checks in the band loop.
    let (start_band, end_band) = (start as usize, end as usize);
    let e_bands = &m.e_bands[..=end_band];
    let pulses = &pulses[..end_band];
    let tf_res = &tf_res[..end_band];
    let collapse_masks = &mut collapse_masks[..channels * end_band];
    let first_bin = |band: usize| (e_bands[band] as usize) << lm;

    let mut lowband_offset = 0;
    let mut update_lowband: i32 = 1;
    let norm_offset = (m.e_bands[start_band] as usize) << lm;
    let theta_rdo_base: i32 =
        i32::from(encode != 0 && y_.is_some() && dual_stereo == 0 && complexity >= 8);
    #[cfg(feature = "qext")]
    let extra_bands = end == NB_QEXT_BANDS as i32 || end == 2;
    #[cfg(feature = "qext")]
    let theta_rdo = if extra_bands { 0 } else { theta_rdo_base };
    #[cfg(not(feature = "qext"))]
    let theta_rdo = theta_rdo_base;
    let resynth: i32 = i32::from(encode == 0 || theta_rdo != 0);
    let blocks: i32 = if short_blocks != 0 { 1 << lm } else { 1 };
    let norm_size = ((m.e_bands[m.nb_ebands - 1] as usize) << lm) - norm_offset;

    let (norm, scratch) = scratch.split_at_mut(MAX_NORM);
    let (ctx_scratch, lowband_scratch) = scratch.split_at_mut(PVQ_SCRATCH_LEN);
    let (lowband_scratch, encode_scratch) = lowband_scratch.split_at_mut(MAX_BAND);
    let (norm, norm2) = norm[..channels * norm_size].split_at_mut(norm_size);

    let (search_scratch, mut rdo) = if encode != 0 {
        let (search, rdo) = encode_scratch.split_at_mut(PVQ_SEARCH_SCRATCH_LEN);
        let rdo = (theta_rdo != 0).then(|| ThetaRdoScratch::new(rdo));
        (Some(search), rdo)
    } else {
        (None, None)
    };

    #[cfg(feature = "qext")]
    let mut ext_balance: i32 = 0;
    #[cfg(feature = "qext")]
    let mut ext_tell: i32 = 0;

    let mut ctx = BandCtx {
        encode,
        resynth,
        m,
        i: 0,
        intensity,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        band_e,
        seed: *seed,
        arch,
        disable_inv,
        theta_round: 0,
        avoid_split_noise: i32::from(blocks > 1),
        scratch: ctx_scratch,
        search_scratch,
        #[cfg(feature = "qext")]
        ext_ec,
        #[cfg(feature = "qext")]
        extra_bits: 0,
        #[cfg(feature = "qext")]
        ext_total_bits,
        #[cfg(feature = "qext")]
        extra_bands,
        #[cfg(feature = "qext")]
        ext_b: 0,
        #[cfg(feature = "qext")]
        cap,
        #[cfg(not(feature = "qext"))]
        _lifetime: PhantomData,
    };

    for band in start_band..end_band {
        let i = band as i32;
        ctx.i = i;
        let last = i32::from(i == end - 1);
        let band_start = first_bin(band);
        let band_end = first_bin(band + 1);
        debug_assert!(band_end > band_start);
        let n = band_end - band_start;
        let n_i32 = n as i32;
        let tell = ec_tell_frac(ec) as i32;
        if i != start {
            balance -= tell;
        }
        let remaining_bits = total_bits - tell - 1;
        ctx.remaining_bits = remaining_bits;
        let b: i32 = if i < coded_bands {
            let curr_balance = celt_sudiv(balance, 3.min(coded_bands - i));
            0.max(16383.min((remaining_bits + 1).min(pulses[band] + curr_balance)))
        } else {
            0
        };
        // QEXT: per-band extension bit allocation
        #[cfg(feature = "qext")]
        let ext_b: i32;
        #[cfg(feature = "qext")]
        {
            if i != start {
                ext_balance += extra_pulses[band - 1] + ext_tell;
            }
            ext_tell = ec_tell_frac(&*ctx.ext_ec) as i32;
            ctx.extra_bits = extra_pulses[band];
            if i != start {
                ext_balance -= ext_tell;
            }
            if i < coded_bands {
                let ext_curr_balance = celt_sudiv(ext_balance, 3.min(coded_bands - i));
                ext_b =
                    0.max(16383.min(
                        (ext_total_bits - ext_tell).min(extra_pulses[band] + ext_curr_balance),
                    ));
            } else {
                ext_b = 0;
            }
            ctx.ext_b = ext_b;
        }
        if resynth != 0
            && (band_start - norm_offset >= n || i == start + 1)
            && (update_lowband != 0 || lowband_offset == 0)
        {
            lowband_offset = band;
        }
        if i == start + 1 {
            special_hybrid_folding(m, norm, norm2, start, 1 << lm, dual_stereo);
        }
        let tf_change: i32 = tf_res[band];
        ctx.tf_change = tf_change;

        // For bands beyond eff_ebands, use norm buffer as dummy X/Y
        let use_norm_xy = i >= m.eff_ebands;
        let have_scratch = !use_norm_xy && (last == 0 || theta_rdo != 0);

        let mut x_cm: u32;
        let mut y_cm: u32;
        // `lowband` is where the band's folding source starts in the norm buffer.
        let lowband = if lowband_offset != 0
            && (spread != SPREAD_AGGRESSIVE || blocks > 1 || tf_change < 0)
        {
            // This ensures we never repeat spectral content within one band.
            let lowband = (first_bin(lowband_offset) - norm_offset).saturating_sub(n);
            let first = lowband + norm_offset;
            let mut fold_start = lowband_offset - 1;
            while first_bin(fold_start) > first {
                fold_start -= 1;
            }
            let mut fold_end = lowband_offset;
            while fold_end < band && first_bin(fold_end) < first + n {
                fold_end += 1;
            }
            x_cm = 0;
            y_cm = 0;
            for masks in
                collapse_masks[channels * fold_start..channels * fold_end].chunks_exact(channels)
            {
                x_cm |= u32::from(masks[0]);
                y_cm |= u32::from(masks[channels - 1]);
            }
            Some(lowband)
        } else {
            y_cm = (((1) << blocks) - 1) as u32;
            x_cm = y_cm;
            None
        };
        // `out` is where the band's own values start in the norm buffer.
        let out = band_start - norm_offset;
        if dual_stereo != 0 && i == intensity {
            dual_stereo = 0;
            if resynth != 0 {
                for (norm, &norm2) in norm[..out].iter_mut().zip(&norm2[..out]) {
                    *norm = 0.5f32 * (*norm + norm2);
                }
            }
        }

        if use_norm_xy {
            // Beyond eff_ebands: use norm buffer as dummy X/Y, no lowband/scratch needed.
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = 0;
            }
            if channels == 2 {
                if dual_stereo != 0 {
                    // channels aliases X and Y to norm in this path; run both channel calls on the same
                    // dummy band to preserve ordering without out-of-range x_/y_ access.
                    let dummy = &mut norm[..n];
                    x_cm = quant_band(
                        &mut ctx,
                        dummy,
                        n_i32,
                        b / 2,
                        blocks,
                        None,
                        lm,
                        None,
                        Q15ONE,
                        None,
                        x_cm as i32,
                        ec,
                    );
                    y_cm = quant_band(
                        &mut ctx,
                        dummy,
                        n_i32,
                        b / 2,
                        blocks,
                        None,
                        lm,
                        None,
                        Q15ONE,
                        None,
                        y_cm as i32,
                        ec,
                    );
                } else {
                    let (dummy_x, dummy_rest) = norm.split_at_mut(n);
                    let dummy_y = &mut dummy_rest[..n];
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        dummy_x,
                        dummy_y,
                        n_i32,
                        b,
                        blocks,
                        None,
                        lm,
                        None,
                        None,
                        (x_cm | y_cm) as i32,
                        ec,
                    );
                    y_cm = x_cm;
                }
            } else {
                let dummy = &mut norm[..n];
                x_cm = quant_band(
                    &mut ctx,
                    dummy,
                    n_i32,
                    b,
                    blocks,
                    None,
                    lm,
                    None,
                    Q15ONE,
                    None,
                    (x_cm | y_cm) as i32,
                    ec,
                );
                y_cm = x_cm;
            }
        } else if dual_stereo != 0
            && let Some(y) = &mut y_
        {
            let x_band = &mut x_[band_start..band_end];
            let y_band = &mut y[band_start..band_end];
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = ext_b / 2;
            }
            let (lowband_x, scratch, lowband_out) =
                split_norm(norm, lowband_scratch, lowband, out, n);
            x_cm = quant_band(
                &mut ctx,
                x_band,
                n_i32,
                b / 2,
                blocks,
                lowband_x,
                lm,
                (last == 0).then_some(lowband_out),
                Q15ONE,
                scratch.filter(|_| have_scratch),
                x_cm as i32,
                ec,
            );
            // Upstream's decoder scratch for the last effective band is that band of X, so Y's
            // copy of its lowband into the scratch overwrites the decoded X.
            let scratch_is_x_band = have_scratch && encode == 0 && i == m.eff_ebands - 1;
            if scratch_is_x_band {
                lowband_scratch[..n].copy_from_slice(x_band);
            }
            #[cfg(feature = "qext")]
            {
                ctx.ext_b = ext_b / 2;
            }
            let (lowband_y, scratch, lowband_out) =
                split_norm(norm2, lowband_scratch, lowband, out, n);
            y_cm = quant_band(
                &mut ctx,
                y_band,
                n_i32,
                b / 2,
                blocks,
                lowband_y,
                lm,
                (last == 0).then_some(lowband_out),
                Q15ONE,
                scratch.filter(|_| have_scratch),
                y_cm as i32,
                ec,
            );
            if scratch_is_x_band {
                x_band.copy_from_slice(&lowband_scratch[..n]);
            }
        } else {
            let x_band = &mut x_[band_start..band_end];
            if let Some(y) = &mut y_ {
                let y_band = &mut y[band_start..band_end];
                if let Some(rdo) = &mut rdo
                    && i < intensity
                {
                    let mut w: [f32; 2] = [0.0; 2];
                    compute_channel_weights(band_e[band], band_e[band + m.nb_ebands], &mut w);
                    let cm: u32 = x_cm | y_cm;
                    let ec_save = ec.save();
                    #[cfg(feature = "qext")]
                    let ext_ec_save = ctx.ext_ec.save();
                    let ctx_save = ctx.snapshot();
                    rdo.x[..n].copy_from_slice(x_band);
                    rdo.y[..n].copy_from_slice(y_band);
                    // Try theta_round = -1
                    ctx.theta_round = -1;
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        x_band,
                        y_band,
                        n_i32,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (last == 0).then_some(lowband_out),
                        scratch,
                        cm as i32,
                        ec,
                    );
                    let dist0: f32 = w[0] * celt_inner_prod(&rdo.x[..n], x_band, n, arch)
                        + w[1] * celt_inner_prod(&rdo.y[..n], y_band, n, arch);
                    let cm2: u32 = x_cm;
                    let ec_save2 = ec.save();
                    #[cfg(feature = "qext")]
                    let ext_ec_save2 = ctx.ext_ec.save();
                    let ctx_save2 = ctx.snapshot();
                    rdo.x2[..n].copy_from_slice(x_band);
                    rdo.y2[..n].copy_from_slice(y_band);
                    if last == 0 {
                        rdo.norm2[..n].copy_from_slice(&norm[out..out + n]);
                    }
                    let bytes = ec_save.offs as usize..ec.storage as usize;
                    let bytes_save = &mut rdo.bytes[..bytes.len()];
                    bytes_save.copy_from_slice(&ec.buf[bytes.clone()]);
                    #[cfg(feature = "qext")]
                    let ext_bytes = ext_ec_save.offs as usize..ext_ec_save.storage as usize;
                    #[cfg(feature = "qext")]
                    let ext_bytes_save = &mut rdo.ext_bytes[..ext_bytes.len()];
                    #[cfg(feature = "qext")]
                    ext_bytes_save.copy_from_slice(&ctx.ext_ec.buf[ext_bytes.clone()]);
                    // Restore state for round +1
                    ec.restore(ec_save);
                    #[cfg(feature = "qext")]
                    ctx.ext_ec.restore(ext_ec_save);
                    ctx.restore(ctx_save);
                    x_band.copy_from_slice(&rdo.x[..n]);
                    y_band.copy_from_slice(&rdo.y[..n]);
                    if i == start + 1 {
                        special_hybrid_folding(m, norm, norm2, start, 1 << lm, dual_stereo);
                    }
                    ctx.theta_round = 1;
                    #[cfg(feature = "qext")]
                    {
                        ctx.ext_b = ext_b;
                    }
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        x_band,
                        y_band,
                        n_i32,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (last == 0).then_some(lowband_out),
                        scratch,
                        cm as i32,
                        ec,
                    );
                    let dist1: f32 = w[0] * celt_inner_prod(&rdo.x[..n], x_band, n, arch)
                        + w[1] * celt_inner_prod(&rdo.y[..n], y_band, n, arch);
                    if dist0 >= dist1 {
                        x_cm = cm2;
                        ec.restore(ec_save2);
                        ctx.restore(ctx_save2);
                        x_band.copy_from_slice(&rdo.x2[..n]);
                        y_band.copy_from_slice(&rdo.y2[..n]);
                        if last == 0 {
                            norm[out..out + n].copy_from_slice(&rdo.norm2[..n]);
                        }
                        ec.buf[bytes].copy_from_slice(bytes_save);
                        #[cfg(feature = "qext")]
                        {
                            ctx.ext_ec.restore(ext_ec_save2);
                            ctx.ext_ec.buf[ext_bytes].copy_from_slice(ext_bytes_save);
                        }
                    }
                } else {
                    ctx.theta_round = 0;
                    let (lowband_x, scratch, lowband_out) =
                        split_norm(norm, lowband_scratch, lowband, out, n);
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        x_band,
                        y_band,
                        n_i32,
                        b,
                        blocks,
                        lowband_x,
                        lm,
                        (last == 0).then_some(lowband_out),
                        scratch.filter(|_| have_scratch),
                        (x_cm | y_cm) as i32,
                        ec,
                    );
                }
            } else {
                // Mono mode (use_norm_xy already handled above)
                let (lowband_x, scratch, lowband_out) =
                    split_norm(norm, lowband_scratch, lowband, out, n);
                x_cm = quant_band(
                    &mut ctx,
                    x_band,
                    n_i32,
                    b,
                    blocks,
                    lowband_x,
                    lm,
                    (last == 0).then_some(lowband_out),
                    Q15ONE,
                    scratch.filter(|_| have_scratch),
                    (x_cm | y_cm) as i32,
                    ec,
                );
            }
            y_cm = x_cm;
        }
        let masks = &mut collapse_masks[channels * band..channels * (band + 1)];
        masks[0] = x_cm as u8;
        masks[channels - 1] = y_cm as u8;
        balance += pulses[band] + tell;
        update_lowband = i32::from(b > n_i32 << BITRES);
        ctx.avoid_split_noise = 0;
    }
    *seed = ctx.seed;
}
