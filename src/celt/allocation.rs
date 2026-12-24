//! Bit allocation.
//!
//! Upstream C: `celt/rate.c`
//! Upstream C: `celt/celt.c`
//! Upstream C: `celt/celt.h`

#[cfg(feature = "qext")]
use crate::celt::energy_quantizer::E_MEANS;
#[cfg(feature = "qext")]
use crate::celt::math::median_of_5;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
use crate::celt::{
    band_quantizer::StereoCoding,
    math::udiv,
    mode::{CustomMode, PULSE_SEARCH_LEN},
    range_coder::{BITRES, Direction, RangeCoder},
};

/// Upstream C: celt/rate.h:FINE_OFFSET
const FINE_OFFSET: i32 = 21;
/// Upstream C: celt/rate.h:MAX_FINE_BITS
pub(crate) const MAX_FINE_BITS: i32 = 8;
/// Upstream C: celt/rate.h:QTHETA_OFFSET_TWOPHASE
pub(crate) const QTHETA_OFFSET_TWOPHASE: i32 = 16;
/// Upstream C: celt/rate.h:QTHETA_OFFSET
pub(crate) const QTHETA_OFFSET: i32 = 4;
/// Upstream C: celt/rate.c:ALLOC_STEPS
const ALLOC_STEPS: i32 = 6;

/// Upstream C: celt/rate.c:LOG2_FRAC_TABLE
const LOG2_FRAC_TABLE: [u8; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

/// Upstream C: celt/celt.h:trim_icdf
pub(crate) const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];

/// Result of [`compute_allocation`], besides the bits of each band.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Allocation {
    /// Bands with bits for more than their energy.
    pub coded_bands: i32,
    /// Bits left over, in eighths.
    pub balance: i32,
    /// First band in intensity stereo.
    pub intensity: i32,
    pub stereo_coding: StereoCoding,
}

/// Upstream C: celt/rate.h:get_pulses
#[inline]
#[must_use]
pub fn get_pulses(i: usize) -> i32 {
    let i = i as i32;
    if i < 8 {
        i
    } else {
        (8 + (i & 7)) << ((i >> 3) - 1)
    }
}

/// Upstream C: celt/rate.h:bits2pulses
#[inline]
#[must_use]
pub fn bits2pulses(m: &CustomMode, band: usize, lm: i32, bits: i32) -> usize {
    let offset = m.cache.index[(lm + 1) as usize * m.nb_ebands + band] as usize;
    let midpoints = &m.cache.midpoints[offset..][..PULSE_SEARCH_LEN];
    let max = midpoints[0] as usize;
    let mut q = 0;
    // The comparisons of a step run in parallel, and those of a binary search do not.
    for step in [16, 4, 1] {
        q += (1..4)
            .map(|j| q + j * step)
            .filter(|&i| (i <= max) & (i32::from(midpoints[i % PULSE_SEARCH_LEN]) < bits - 1))
            .count()
            * step;
    }
    q
}

/// Upstream C: celt/rate.h:pulses2bits
#[inline]
#[must_use]
pub fn pulses2bits(m: &CustomMode, band: usize, lm: i32, pulses: usize) -> i32 {
    let cache_off = m.cache.index[(lm + 1) as usize * m.nb_ebands + band] as usize;
    let cache = &m.cache.bits[cache_off..];
    if pulses == 0 {
        0
    } else {
        i32::from(cache[pulses]) + 1
    }
}

/// Upstream C: celt/rate.c:interp_bits2pulses
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn interp_bits2pulses(
    m: &CustomMode,
    start: i32,
    end: i32,
    skip_start: i32,
    bits1: &[i32],
    bits2: &[i32],
    thresh: &[i32],
    cap: &[i32],
    mut total: i32,
    skip_rsv: i32,
    mut intensity: i32,
    mut intensity_rsv: i32,
    stereo_coding: StereoCoding,
    mut dual_stereo_rsv: i32,
    bits: &mut [i32],
    ebits: &mut [i32],
    fine_priority: &mut [bool],
    c: i32,
    lm: i32,
    ec: &mut RangeCoder<'_>,
    direction: Direction,
    prev: i32,
    signal_bandwidth: i32,
) -> Allocation {
    let encode = direction == Direction::Encode;
    let mut psum: i32;
    let mut j: i32;
    let stereo: i32 = i32::from(c > 1);
    let log_m: i32 = lm << BITRES;
    let mut coded_bands: i32;
    let alloc_floor: i32 = c << BITRES;
    let mut left: i32;
    let mut percoeff: i32;
    let mut balance: i32;
    let mut lo: i32 = 0;
    let mut hi: i32 = (1) << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid: i32 = (lo + hi) >> 1;
        psum = 0;
        let bits_of = |j: usize| bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
        let mut bands = (start as usize..end as usize).rev();
        for j in bands.by_ref() {
            let tmp = bits_of(j);
            if tmp >= thresh[j] {
                psum += tmp.min(cap[j]);
                break;
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        // Below a band that reaches its threshold, every band counts in full.
        for j in bands {
            psum += bits_of(j).min(cap[j]);
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    psum = 0;
    let mut done = false;
    j = end;
    loop {
        let fresh1 = j;
        j -= 1;
        if fresh1 <= start {
            break;
        }
        let mut tmp_0: i32 = bits1[j as usize] + ((lo * bits2[j as usize]) >> ALLOC_STEPS);
        done |= tmp_0 >= thresh[j as usize];
        if !done {
            if tmp_0 >= alloc_floor {
                tmp_0 = alloc_floor;
            } else {
                tmp_0 = 0;
            }
        }
        tmp_0 = tmp_0.min(cap[j as usize]);
        bits[j as usize] = tmp_0;
        psum += tmp_0;
    }
    coded_bands = end;
    loop {
        let band_width: i32;
        let mut band_bits: i32;
        let rem: i32;
        j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        } else {
            left = total - psum;
            percoeff = udiv(
                left as u32,
                (i32::from(m.ebands[coded_bands as usize]) - i32::from(m.ebands[start as usize]))
                    as u32,
            ) as i32;
            left -= (i32::from(m.ebands[coded_bands as usize])
                - i32::from(m.ebands[start as usize]))
                * percoeff;
            rem = (left - (i32::from(m.ebands[j as usize]) - i32::from(m.ebands[start as usize])))
                .max(0);
            band_width =
                i32::from(m.ebands[coded_bands as usize]) - i32::from(m.ebands[j as usize]);
            band_bits = bits[j as usize] + percoeff * band_width + rem;
            if band_bits >= thresh[j as usize].max(alloc_floor + ((1) << 3)) {
                if encode {
                    let mut depth_threshold: i32 = 0;
                    if coded_bands > 17 {
                        depth_threshold = if j < prev { 7 } else { 9 };
                    }
                    let is_last = coded_bands <= start + 2
                        || band_bits > (depth_threshold * band_width) << lm << BITRES >> 4
                            && j <= signal_bandwidth;
                    ec.encode_bit_logp(is_last, 1);
                    if is_last {
                        break;
                    }
                } else if ec.decode_bit_logp(1) {
                    break;
                }
                psum += (1) << BITRES;
                band_bits -= (1) << BITRES;
            }
            psum -= bits[j as usize] + intensity_rsv;
            if intensity_rsv > 0 {
                intensity_rsv = i32::from(LOG2_FRAC_TABLE[(j - start) as usize]);
            }
            psum += intensity_rsv;
            if band_bits >= alloc_floor {
                psum += alloc_floor;
                bits[j as usize] = alloc_floor;
            } else {
                bits[j as usize] = 0;
            }
            coded_bands -= 1;
        }
    }
    debug_assert!(coded_bands > start);
    if intensity_rsv > 0 {
        if encode {
            intensity = intensity.min(coded_bands);
            ec.encode_uint((intensity - start) as u32, (coded_bands + 1 - start) as u32);
        } else {
            intensity = (start as u32)
                .wrapping_add(ec.decode_uint((coded_bands + 1 - start) as u32))
                as i32;
        }
    } else {
        intensity = 0;
    }
    if intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    let mut dual_stereo = false;
    if dual_stereo_rsv > 0 {
        if encode {
            dual_stereo = stereo_coding == StereoCoding::Dual;
            ec.encode_bit_logp(dual_stereo, 1);
        } else {
            dual_stereo = ec.decode_bit_logp(1);
        }
    }
    left = total - psum;
    percoeff = udiv(
        left as u32,
        (i32::from(m.ebands[coded_bands as usize]) - i32::from(m.ebands[start as usize])) as u32,
    ) as i32;
    left -= (i32::from(m.ebands[coded_bands as usize]) - i32::from(m.ebands[start as usize]))
        * percoeff;
    j = start;
    while j < coded_bands {
        bits[j as usize] +=
            percoeff * (i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize]));
        j += 1;
    }
    j = start;
    while j < coded_bands {
        let tmp_1: i32 =
            left.min(i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize]));
        bits[j as usize] += tmp_1;
        left -= tmp_1;
        j += 1;
    }
    balance = 0;
    j = start;
    while j < coded_bands {
        let den: i32;
        let mut offset: i32;
        let nc_log_n: i32;
        let mut excess: i32;

        debug_assert!(bits[j as usize] >= 0);
        let n0: i32 = i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize]);
        let n: i32 = n0 << lm;
        let bit: i32 = bits[j as usize] + balance;
        if n > 1 {
            excess = (bit - cap[j as usize]).max(0);
            bits[j as usize] = bit - excess;
            den = c * n
                + (if c == 2 && n > 2 && !dual_stereo && j < intensity {
                    1
                } else {
                    0
                });
            nc_log_n = den * (i32::from(m.log_n[j as usize]) + log_m);
            offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << BITRES >> 2;
            }
            if bits[j as usize] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j as usize] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            ebits[j as usize] = (bits[j as usize] + offset + (den << (BITRES - 1))).max(0);
            ebits[j as usize] = (udiv(ebits[j as usize] as u32, den as u32) >> BITRES) as i32;
            if c * ebits[j as usize] > bits[j as usize] >> BITRES {
                ebits[j as usize] = bits[j as usize] >> stereo >> BITRES;
            }
            ebits[j as usize] = ebits[j as usize].min(8);
            fine_priority[j as usize] =
                ebits[j as usize] * (den << BITRES) >= bits[j as usize] + offset;
            bits[j as usize] -= (c * ebits[j as usize]) << BITRES;
        } else {
            excess = (bit - (c << 3)).max(0);
            bits[j as usize] = bit - excess;
            ebits[j as usize] = 0;
            fine_priority[j as usize] = true;
        }
        if excess > 0 {
            let extra_fine: i32 =
                (excess >> (stereo + BITRES)).min(MAX_FINE_BITS - ebits[j as usize]);
            ebits[j as usize] += extra_fine;
            let extra_bits: i32 = (extra_fine * c) << BITRES;
            fine_priority[j as usize] = extra_bits >= excess - balance;
            excess -= extra_bits;
        }
        balance = excess;
        debug_assert!(bits[j as usize] >= 0);
        debug_assert!(ebits[j as usize] >= 0);
        j += 1;
    }
    while j < end {
        ebits[j as usize] = bits[j as usize] >> stereo >> BITRES;
        debug_assert!((c * ebits[j as usize]) << 3 == bits[j as usize]);
        bits[j as usize] = 0;
        fine_priority[j as usize] = ebits[j as usize] < 1;
        j += 1;
    }
    Allocation {
        coded_bands,
        balance,
        intensity,
        stereo_coding: if dual_stereo {
            StereoCoding::Dual
        } else {
            StereoCoding::Joint
        },
    }
}

/// Computes the bits of each band, and codes the parameters the decoder cannot derive.
///
/// The encoder passes its choice in `intensity` and `stereo_coding`, and the decoder reads both
/// from the packet.
///
/// Upstream C: celt/rate.c:clt_compute_allocation
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn compute_allocation(
    m: &CustomMode,
    start: i32,
    end: i32,
    offsets: &[i32],
    cap: &[i32],
    alloc_trim: i32,
    intensity: i32,
    stereo_coding: StereoCoding,
    mut total: i32,
    pulses: &mut [i32],
    ebits: &mut [i32],
    fine_priority: &mut [bool],
    c: i32,
    lm: i32,
    ec: &mut RangeCoder<'_>,
    direction: Direction,
    prev: i32,
    signal_bandwidth: i32,
) -> Allocation {
    let mut j: i32;
    let len: i32 = m.nb_ebands as i32;
    let mut skip_start: i32;

    let mut intensity_rsv: i32;
    let mut dual_stereo_rsv: i32;
    total = total.max(0);
    skip_start = start;
    let skip_rsv: i32 = if total >= (1) << BITRES {
        (1) << BITRES
    } else {
        0
    };
    total -= skip_rsv;
    dual_stereo_rsv = 0;
    intensity_rsv = 0;
    if c == 2 {
        intensity_rsv = i32::from(LOG2_FRAC_TABLE[(end - start) as usize]);
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1) << BITRES {
                (1) << BITRES
            } else {
                0
            };
            total -= dual_stereo_rsv;
        }
    }
    let mut bits1 = [0i32; 21];
    let mut bits2 = [0i32; 21];
    let mut thresh = [0i32; 21];
    let mut trim_offset = [0i32; 21];
    j = start;
    while j < end {
        thresh[j as usize] = (c << 3).max(
            (3 * (i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize])))
                << lm
                << 3
                >> 4,
        );
        trim_offset[j as usize] = (c
            * (i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize]))
            * (alloc_trim - 5 - lm)
            * (end - j - 1)
            * ((1) << (lm + BITRES)))
            >> 6;
        if (i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize])) << lm == 1 {
            trim_offset[j as usize] -= c << BITRES;
        }
        j += 1;
    }
    let mut lo: i32 = 1;
    let mut hi: i32 = m.nb_alloc_vectors - 1;
    loop {
        let mut psum: i32 = 0;
        let mid: i32 = (lo + hi) >> 1;
        let bits_of = |j: usize| {
            let n: i32 = i32::from(m.ebands[j + 1]) - i32::from(m.ebands[j]);
            let mut bitsj: i32 =
                (c * n * i32::from(m.alloc_vectors[mid as usize * m.nb_ebands + j])) << lm >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj + offsets[j]
        };
        let mut bands = (start as usize..end as usize).rev();
        for j in bands.by_ref() {
            let bitsj = bits_of(j);
            if bitsj >= thresh[j] {
                psum += bitsj.min(cap[j]);
                break;
            } else if bitsj >= c << BITRES {
                psum += c << BITRES;
            }
        }
        // Below a band that reaches its threshold, every band counts in full.
        for j in bands {
            psum += bits_of(j).min(cap[j]);
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
        if lo > hi {
            break;
        }
    }
    let fresh3 = lo;
    lo -= 1;
    hi = fresh3;
    j = start;
    while j < end {
        let n_0: i32 = i32::from(m.ebands[(j + 1) as usize]) - i32::from(m.ebands[j as usize]);
        let mut bits1j: i32 =
            (c * n_0 * i32::from(m.alloc_vectors[(lo * len + j) as usize])) << lm >> 2;
        let mut bits2j: i32 = if hi >= m.nb_alloc_vectors {
            cap[j as usize]
        } else {
            (c * n_0 * i32::from(m.alloc_vectors[(hi * len + j) as usize])) << lm >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j as usize]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j as usize]).max(0);
        }
        if lo > 0 {
            bits1j += offsets[j as usize];
        }
        bits2j += offsets[j as usize];
        if offsets[j as usize] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j as usize] = bits1j;
        bits2[j as usize] = bits2j;
        j += 1;
    }

    interp_bits2pulses(
        m,
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        skip_rsv,
        intensity,
        intensity_rsv,
        stereo_coding,
        dual_stereo_rsv,
        pulses,
        ebits,
        fine_priority,
        c,
        lm,
        ec,
        direction,
        prev,
        signal_bandwidth,
    )
}

// ---------------------------------------------------------------------------
// QEXT extra allocation — depth-based bit allocation for extended bands
// ---------------------------------------------------------------------------

/// Upstream C: celt/rate.c:last_zero
#[cfg(feature = "qext")]
const LAST_ZERO: [u8; 3] = [64, 50, 0];
/// Upstream C: celt/rate.c:last_cap
#[cfg(feature = "qext")]
const LAST_CAP: [u8; 3] = [110, 60, 0];
/// Upstream C: celt/rate.c:last_other
#[cfg(feature = "qext")]
const LAST_OTHER: [u8; 4] = [120, 112, 70, 0];

impl RangeCoder<'_> {
    /// Context-adaptive entropy encoding of a depth value.
    ///
    /// Upstream C: celt/rate.c:ec_enc_depth
    #[cfg(feature = "qext")]
    fn encode_depth(&mut self, depth: i32, cap: i32, last: &mut i32) {
        let mut sym = 3;
        if depth == *last {
            sym = 2;
        }
        if depth == cap {
            sym = 1;
        }
        if depth == 0 {
            sym = 0;
        }
        if *last == 0 {
            self.encode_icdf(sym.min(2), &LAST_ZERO, 7);
        } else if *last == cap {
            self.encode_icdf(sym.min(2), &LAST_CAP, 7);
        } else {
            self.encode_icdf(sym, &LAST_OTHER, 7);
        }
        if sym == 3 {
            self.encode_uint((depth - 1) as u32, cap as u32);
        }
        *last = depth;
    }

    /// Context-adaptive entropy decoding of a depth value.
    ///
    /// Upstream C: celt/rate.c:ec_dec_depth
    #[cfg(feature = "qext")]
    fn decode_depth(&mut self, cap: i32, last: &mut i32) -> i32 {
        let sym = if *last == 0 {
            let s = self.decode_icdf(&LAST_ZERO, 7);
            if s == 2 { 3 } else { s }
        } else if *last == cap {
            let s = self.decode_icdf(&LAST_CAP, 7);
            if s == 2 { 3 } else { s }
        } else {
            self.decode_icdf(&LAST_OTHER, 7)
        };
        let depth = if sym == 0 {
            0
        } else if sym == 1 {
            cap
        } else if sym == 2 {
            *last
        } else {
            1 + self.decode_uint(cap as u32) as i32
        };
        *last = depth;
        depth
    }
}

/// Compute extra bit allocation (depth) for QEXT extended bands.
///
/// On encode: analyses the spectrum, computes depth per band, entropy-codes the depths.
/// On decode: reads the depths from the bitstream.
/// For both: converts depth to `extra_pulses` and `extra_equant` per band.
///
/// `qext_mode`: the QEXT mode (or None if no QEXT bands).
/// `qext_end`: number of QEXT bands to allocate for.
/// `band_log_e` / `qext_band_log_e`: per-band log energies. The encoder passes them, and `None`
/// selects decoding.
/// `total`: total bits available for extra allocation (in BITRES units).
/// `extra_pulses` / `extra_equant`: output arrays, length = end + qext_end.
/// `tone_freq`, `toneishness`: tone detection parameters (encoder only).
///
/// Upstream C: celt/rate.c:clt_compute_extra_allocation
#[cfg(feature = "qext")]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn compute_extra_allocation(
    m: &CustomMode,
    qext_mode: Option<&CustomMode>,
    start: i32,
    end: i32,
    qext_end: i32,
    band_log_e: Option<&[f32]>,
    qext_band_log_e: Option<&[f32]>,
    total: i32,
    extra_pulses: &mut [i32],
    extra_equant: &mut [i32],
    c: i32,
    lm: i32,
    ec: &mut RangeCoder<'_>,
    tone_freq: f32,
    toneishness: f32,
) {
    let mut last: i32 = 0;
    let tot_bands: i32;
    let tot_samples: i32;

    if let Some(qm) = qext_mode {
        debug_assert!(end == m.nb_ebands as i32);
        tot_bands = end + qext_end;
        tot_samples = (i32::from(qm.ebands[qext_end as usize]) * c) << lm;
    } else {
        tot_bands = end;
        tot_samples =
            ((i32::from(m.ebands[end as usize]) - i32::from(m.ebands[start as usize])) * c) << lm;
    }

    // Max bands: 21 standard + 14 QEXT = 35; use stack buffers.
    const MAX_BANDS: usize = 40;
    debug_assert!((tot_bands as usize) <= MAX_BANDS);
    let mut cap = [0i32; MAX_BANDS];
    for i in start..end {
        cap[i as usize] = 12;
    }
    if qext_mode.is_some() {
        for i in 0..qext_end {
            cap[(end + i) as usize] = 14;
        }
    }

    if total <= 0 {
        for i in start..(m.nb_ebands as i32 + qext_end) {
            extra_pulses[i as usize] = 0;
            extra_equant[i as usize] = 0;
        }
        return;
    }

    let mut depth = [0i32; MAX_BANDS];

    if let Some(band_log_e) = band_log_e {
        let mut flat_e = [0.0f32; MAX_BANDS];
        let mut min_arr = [0.0f32; MAX_BANDS];
        let mut ncoef = [0i32; MAX_BANDS];

        for i in start..end {
            let iu = i as usize;
            ncoef[iu] = ((i32::from(m.ebands[iu + 1]) - i32::from(m.ebands[iu])) * c) << lm;
        }

        // Remove the effect of band width, E_MEANS and pre-emphasis to compute flat spectrum.
        for i in start..end {
            let iu = i as usize;
            flat_e[iu] = band_log_e[iu] - 0.0625 * f32::from(m.log_n[iu]) + E_MEANS[iu]
                - 0.0062 * (i + 5) as f32 * (i + 5) as f32;
            min_arr[iu] = 0.0;
        }
        if c == 2 {
            for i in start..end {
                let iu = i as usize;
                let alt = band_log_e[m.nb_ebands + iu] - 0.0625 * f32::from(m.log_n[iu])
                    + E_MEANS[iu]
                    - 0.0062 * (i + 5) as f32 * (i + 5) as f32;
                if alt > flat_e[iu] {
                    flat_e[iu] = alt;
                }
            }
        }
        flat_e[(end - 1) as usize] += 2.0; // QCONST16(2.f, 10) = 2.0 in float

        if let (Some(qm), Some(qext_band_log_e)) = (qext_mode, qext_band_log_e) {
            let mut min_depth: f32 = 0.0;
            // If we have enough bits, give at least 1 bit of depth to all higher bands.
            if total
                >= ((3
                    * c
                    * (i32::from(qm.ebands[qext_end as usize])
                        - i32::from(qm.ebands[start as usize])))
                    << lm)
                    << BITRES
                && (toneishness < 0.98 || tone_freq > 1.33)
            {
                min_depth = 1.0; // QCONST16(1.f, 10) = 1.0 in float
            }
            for i in 0..qext_end {
                let iu = i as usize;
                let eid = (end + i) as usize;
                ncoef[eid] = ((i32::from(qm.ebands[iu + 1]) - i32::from(qm.ebands[iu])) * c) << lm;
                min_arr[eid] = min_depth;
            }
            for i in 0..qext_end {
                let iu = i as usize;
                let eid = (end + i) as usize;
                flat_e[eid] = qext_band_log_e[iu] - 0.0625 * f32::from(qm.log_n[iu]) + E_MEANS[iu]
                    - 0.0062 * (end + i + 5) as f32 * (end + i + 5) as f32;
            }
            if c == 2 {
                for i in 0..qext_end {
                    let iu = i as usize;
                    let eid = (end + i) as usize;
                    let alt = qext_band_log_e[NB_QEXT_BANDS + iu]
                        - 0.0625 * f32::from(qm.log_n[iu])
                        + E_MEANS[iu]
                        - 0.0062 * (end + i + 5) as f32 * (end + i + 5) as f32;
                    if alt > flat_e[eid] {
                        flat_e[eid] = alt;
                    }
                }
            }
        }

        // Median filter to smooth spectrum
        let mut follower = [0.0f32; MAX_BANDS];
        for i in (start + 2)..(tot_bands - 2) {
            follower[i as usize] = median_of_5(&flat_e[(i - 2) as usize..]);
        }
        follower[start as usize] = follower[(start + 2) as usize];
        follower[(start + 1) as usize] = follower[(start + 2) as usize];
        follower[(tot_bands - 1) as usize] = follower[(tot_bands - 3) as usize];
        follower[(tot_bands - 2) as usize] = follower[(tot_bands - 3) as usize];

        // Monotonic increase from left
        for i in (start + 1)..tot_bands {
            let iu = i as usize;
            follower[iu] = follower[iu].max(follower[iu - 1] - 1.0);
        }
        // Monotonic increase from right
        for i in (start..=(tot_bands - 2)).rev() {
            let iu = i as usize;
            follower[iu] = follower[iu].max(follower[iu + 1] - 1.0);
        }

        // Blend out the follower based on tone content
        for i in start..tot_bands {
            let iu = i as usize;
            flat_e[iu] -= (1.0 - toneishness) * follower[iu];
        }
        // QEXT boost
        if qext_mode.is_some() {
            for i in 0..qext_end {
                let eid = (end + i) as usize;
                flat_e[eid] = flat_e[eid] + 3.0 + 0.2 * i as f32;
            }
        }

        // Approximate fill level assuming all bands contribute fully.
        let mut sum: f32 = 0.0;
        for i in start..tot_bands {
            let iu = i as usize;
            sum += ncoef[iu] as f32 * flat_e[iu];
        }
        // The float build's `SHL32(x, 10)` leaves `x` unscaled, so the budget and caps stay in
        // whole bits here.
        let total_shifted = total >> BITRES;
        let mut fill: f32 = (total_shifted as f32 + sum) / tot_samples as f32;

        // Iteratively refine the fill level considering depth min and cap.
        for _iter in 0..10 {
            sum = 0.0;
            for i in start..tot_bands {
                let iu = i as usize;
                let clamped = (flat_e[iu] - fill).max(min_arr[iu]).min(cap[iu] as f32);
                sum += ncoef[iu] as f32 * clamped;
            }
            fill -= (total_shifted as f32 - sum) / tot_samples as f32;
        }

        // Convert fill level to depth and encode
        for i in start..tot_bands {
            let iu = i as usize;
            let clamped = (flat_e[iu] - fill).max(min_arr[iu]).min(cap[iu] as f32);
            // Upstream rounds with the double `.5`.
            depth[iu] = (0.5 + f64::from(4.0 * clamped)).floor() as i32;

            if ec.tell_frac() + 80 < (ec.storage * 8) << BITRES {
                ec.encode_depth(depth[iu], 4 * cap[iu], &mut last);
            } else {
                depth[iu] = 0;
            }
        }
    } else {
        // Decode path
        for i in start..tot_bands {
            let iu = i as usize;
            if ec.tell_frac() + 80 < (ec.storage * 8) << BITRES {
                depth[iu] = ec.decode_depth(4 * cap[iu], &mut last);
            } else {
                depth[iu] = 0;
            }
        }
    }

    // Convert depth to extra_equant and extra_pulses for main bands
    for i in start..end {
        let iu = i as usize;
        extra_equant[iu] = (depth[iu] + 3) >> 2;
        extra_pulses[iu] = ((((i32::from(m.ebands[iu + 1]) - i32::from(m.ebands[iu])) << lm) - 1)
            * c
            * depth[iu]
            * (1 << BITRES)
            + 2)
            >> 2;
    }
    // Convert for QEXT bands
    if let Some(qm) = qext_mode {
        for i in 0..qext_end {
            let iu = i as usize;
            let eid = (end + i) as usize;
            extra_equant[eid] = (depth[eid] + 3) >> 2;
            extra_pulses[eid] =
                ((((i32::from(qm.ebands[iu + 1]) - i32::from(qm.ebands[iu])) << lm) - 1)
                    * c
                    * depth[eid]
                    * (1 << BITRES)
                    + 2)
                    >> 2;
        }
    }
}

/// Upstream C: celt/celt.c:init_caps
pub(crate) fn init_caps(m: &CustomMode, cap: &mut [i32], lm: i32, c: i32) {
    for (i, cap_i) in cap.iter_mut().enumerate().take(m.nb_ebands) {
        let n = (i32::from(m.ebands[i + 1]) - i32::from(m.ebands[i])) << lm;
        *cap_i = ((i32::from(m.cache.caps[m.nb_ebands * (2 * lm as usize + c as usize - 1) + i])
            + 64)
            * c
            * n)
            >> 2;
    }
}

#[cfg(test)]
mod test {
    use super::bits2pulses;
    #[cfg(feature = "qext")]
    use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
    use crate::celt::mode::{CustomMode, STATIC_MODE_LIST};

    fn search_costs(costs: &[u8], budget: i32) -> i32 {
        let (mut lo, mut hi) = (0, costs[0] as usize);
        for _ in 0..6 {
            let mid = (lo + hi + 1) >> 1;
            if i32::from(costs[mid]) >= budget - 1 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let below = if lo == 0 { -1 } else { i32::from(costs[lo]) };
        let is_nearer_below = budget - 1 - below <= i32::from(costs[hi]) - (budget - 1);
        (if is_nearer_below { lo } else { hi }) as i32
    }

    fn check_all_rows(m: &CustomMode) {
        for (i, &start) in m.cache.index.iter().enumerate().filter(|&(_, &s)| s >= 0) {
            let (lm, band) = ((i / m.nb_ebands) as i32 - 1, (i % m.nb_ebands) as i32);
            let costs = &m.cache.bits[start as usize..];
            for budget in -300..2000 {
                let expected = search_costs(costs, budget);
                let q = bits2pulses(m, band as usize, lm, budget) as i32;
                assert_eq!(q, expected, "band {band}, lm {lm}, budget {budget}");
            }
        }
    }

    #[test]
    fn bits2pulses_finds_the_result_of_a_binary_search_of_the_costs() {
        for m in STATIC_MODE_LIST {
            check_all_rows(m);
            #[cfg(feature = "qext")]
            check_all_rows(&CustomMode {
                nb_ebands: NB_QEXT_BANDS,
                cache: m.qext_cache,
                ..*m
            });
        }
    }
}
