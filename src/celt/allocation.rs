//! Bit allocation.
// Upstream C: `celt/rate.c`
// Upstream C: `celt/celt.c`
// Upstream C: `celt/celt.h`

#[cfg(feature = "qext")]
use crate::celt::energy_quantizer::E_MEANS;
#[cfg(feature = "qext")]
use crate::celt::math::median_of_5;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::tone::Tone;
use crate::celt::{
    band_quantizer::StereoCoding,
    encoder::MAX_BANDS,
    math::udiv,
    mode::{BandRange, CustomMode, PULSE_SEARCH_LEN},
    range_coder::{BITRES, RangeCoder},
};
#[cfg(feature = "qext")]
use crate::float;

/// Bits subtracted from the share of the fine energy, in eighths.
// Upstream C: celt/rate.h:FINE_OFFSET
const FINE_OFFSET: i32 = 21;
/// The most fine energy bits of a band in one channel.
///
/// More than that is useless because that's about as far as PVQ can go.
// Upstream C: celt/rate.h:MAX_FINE_BITS
pub(crate) const MAX_FINE_BITS: i32 = 8;
/// The value of [`QTHETA_OFFSET`] for a stereo band of two bins.
// Upstream C: celt/rate.h:QTHETA_OFFSET_TWOPHASE
pub(crate) const QTHETA_OFFSET_TWOPHASE: i32 = 16;
/// Bits subtracted from the resolution of the angle in a split band, in eighths.
// Upstream C: celt/rate.h:QTHETA_OFFSET
pub(crate) const QTHETA_OFFSET: i32 = 4;
/// Base-2 logarithm of the interpolation steps between two allocation vectors.
// Upstream C: celt/rate.c:ALLOC_STEPS
const ALLOC_STEPS: i32 = 6;

/// Bits of a uniform choice between `i + 1` values, in eighths and rounded up.
// Upstream C: celt/rate.c:LOG2_FRAC_TABLE
const LOG2_FRAC_TABLE: [u8; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

/// Distribution of the allocation trim, from 0 to 10. The most likely value is 5.
// Upstream C: celt/celt.h:trim_icdf
pub(crate) const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];

/// Choices of the encoder that shape the allocation. The decoder only reads their results.
#[derive(Copy, Clone, Debug)]
pub(crate) struct AllocationChoices {
    /// First band to use intensity stereo.
    pub intensity: usize,
    pub stereo_coding: StereoCoding,
    /// [`Allocation::coded_bands`] of the frames before, with a change of at most 1 per frame.
    ///
    /// The first frame after a reset sets the value directly.
    pub prev_coded_bands: usize,
    /// Last band with a relevant signal.
    pub signal_bandwidth: usize,
}

/// Bits of each band, and the parameters the packet carries for them.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Allocation {
    /// Bits for the shape of each band, in eighths.
    pub pulses: [i32; MAX_BANDS],
    /// Bits for the fine energy of each band, per channel.
    pub fine_quant: [i32; MAX_BANDS],
    /// Bands that get remaining bits only after the others.
    pub fine_priority: [bool; MAX_BANDS],
    /// Last band to receive bits + 1. The bands from here on only have bits for their energy.
    pub coded_bands: usize,
    /// Remaining bits over the cap for the rebalancing in [`quant_all_bands`], in eighths.
    ///
    /// [`quant_all_bands`]: crate::celt::band_quantizer::quant_all_bands
    pub balance: i32,
    /// First band to use intensity stereo.
    pub intensity: usize,
    pub stereo_coding: StereoCoding,
}

/// Returns the pulses at index `i` in a row of [`PulseCache::bits`].
///
/// The row holds every number up to 16, and 8 numbers for each octave above.
///
/// [`PulseCache::bits`]: crate::celt::mode::PulseCache::bits
// Upstream C: celt/rate.h:get_pulses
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

/// Returns the index of the pulses that cost closest to `bits` eighths of a bit.
///
/// `lm` is -1 for half the bins of a band in a frame of 2.5 ms.
// Upstream C: celt/rate.h:bits2pulses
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

/// Returns the cost of the pulses at an index of [`bits2pulses`], in eighths of a bit.
// Upstream C: celt/rate.h:pulses2bits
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

/// Fits an allocation between `bits1` and `bits1 + bits2` into `total`.
///
/// This divides the bits of each band between its shape and its fine energy.
///
/// All amounts are in eighths of a bit. The bands up to `skip_start` are never skipped. Above them,
/// the last band with shape bits reaches its `thresh`. `skip_rsv` pays for the end of the skipping.
// Upstream C: celt/rate.c:interp_bits2pulses
#[inline]
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
fn interp_bits2pulses(
    range: &BandRange<'_>,
    skip_start: usize,
    bits1: &[i32; MAX_BANDS],
    bits2: &[i32; MAX_BANDS],
    thresh: &[i32; MAX_BANDS],
    cap: &[i32; MAX_BANDS],
    mut total: i32,
    skip_rsv: i32,
    mut intensity_rsv: i32,
    mut dual_stereo_rsv: i32,
    choices: Option<&AllocationChoices>,
    ec: &mut RangeCoder<'_>,
) -> Allocation {
    let &BandRange {
        mode: &CustomMode { ebands, log_n, .. },
        start,
        end,
        lm,
        channels,
    } = range;
    let band_width = |j: usize| i32::from(ebands[j + 1]) - i32::from(ebands[j]);
    let c = channels as i32;
    let stereo = i32::from(channels > 1);
    let log_m = lm << BITRES;
    let alloc_floor = c << BITRES;
    let mut bits = [0; MAX_BANDS];
    let mut ebits = [0; MAX_BANDS];
    let mut fine_priority = [false; MAX_BANDS];
    let mut lo = 0;
    let mut hi = 1 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0;
        let bits_of = |j: usize| bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
        let mut bands = (start..end).rev();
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
    let mut psum = 0;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((lo * bits2[j]) >> ALLOC_STEPS);
        done |= tmp >= thresh[j];
        if !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        }
        bits[j] = tmp.min(cap[j]);
        psum += bits[j];
    }

    let mut coded_bands = end;
    let mut bins = i32::from(ebands[end]) - i32::from(ebands[start]);
    loop {
        let j = coded_bands - 1;
        // Without the first band, no band could use the bits. A boosted band stays, because the
        // packet just gave it extra bits.
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        // The bits this band would get, with those of the skipped bands above it.
        let mut left = total - psum;
        let percoeff = udiv(left as u32, bins as u32) as i32;
        left -= bins * percoeff;
        let width = band_width(j);
        let rem = (left - (bins - width)).max(0);
        let mut band_bits = bits[j] + percoeff * width + rem;
        // Below the threshold, the band is skipped without a flag, so there are bits for each flag.
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            if let Some(choices) = choices {
                // The packet codes this choice, so any rule works. In sixteenths of a bit for each
                // bin, the thresholds have a hysteresis that keeps bands from toggling.
                let depth_threshold = match coded_bands {
                    ..=17 => 0,
                    _ if j < choices.prev_coded_bands => 7,
                    _ => 9,
                };
                let is_last = coded_bands <= start + 2
                    || band_bits > (depth_threshold * width) << lm << BITRES >> 4
                        && j <= choices.signal_bandwidth;
                ec.encode_bit_logp(is_last, 1);
                if is_last {
                    break;
                }
            } else if ec.decode_bit_logp(1) {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = i32::from(LOG2_FRAC_TABLE[j - start]);
        }
        psum += intensity_rsv;
        bits[j] = if band_bits >= alloc_floor {
            alloc_floor
        } else {
            0
        };
        psum += bits[j];
        bins -= width;
        coded_bands -= 1;
    }
    debug_assert!(coded_bands > start);

    let mut intensity = 0;
    if intensity_rsv > 0 {
        let positions = (coded_bands + 1 - start) as u32;
        if let Some(choices) = choices {
            intensity = choices.intensity.min(coded_bands);
            ec.encode_uint((intensity - start) as u32, positions);
        } else {
            intensity = start + ec.decode_uint(positions) as usize;
        }
    }
    if intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    let mut stereo_coding = StereoCoding::Joint;
    if dual_stereo_rsv > 0 {
        if let Some(choices) = choices {
            stereo_coding = choices.stereo_coding;
            ec.encode_bit_logp(stereo_coding == StereoCoding::Dual, 1);
        } else if ec.decode_bit_logp(1) {
            stereo_coding = StereoCoding::Dual;
        }
    }

    let mut left = total - psum;
    let percoeff = udiv(left as u32, bins as u32) as i32;
    left -= bins * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * band_width(j);
    }
    for j in start..coded_bands {
        let extra = left.min(band_width(j));
        bits[j] += extra;
        left -= extra;
    }

    let mut balance = 0;
    for j in start..coded_bands {
        debug_assert!(bits[j] >= 0);
        let n = band_width(j) << lm;
        let bit = bits[j] + balance;
        let mut excess;
        if n > 1 {
            excess = (bit - cap[j]).max(0);
            bits[j] = bit - excess;
            // The angle between mid and side is one more degree of freedom.
            let has_theta =
                channels == 2 && n > 2 && stereo_coding == StereoCoding::Joint && j < intensity;
            let den = c * n + i32::from(has_theta);
            let nc_log_n = den * (i32::from(log_n[j]) + log_m);
            // The fine energy gets `log2(n) / 2` bits more than a bin, less `FINE_OFFSET`. Two bins
            // are the only size that does not match this curve.
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << BITRES >> 2;
            }
            // The second and the third fine energy bit start at lower rates.
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            ebits[j] = (bits[j] + offset + (den << (BITRES - 1))).max(0);
            ebits[j] = (udiv(ebits[j] as u32, den as u32) >> BITRES) as i32;
            if c * ebits[j] > bits[j] >> BITRES {
                ebits[j] = bits[j] >> stereo >> BITRES;
            }
            ebits[j] = ebits[j].min(MAX_FINE_BITS);
            fine_priority[j] = ebits[j] * (den << BITRES) >= bits[j] + offset;
            bits[j] -= (c * ebits[j]) << BITRES;
        } else {
            // A single bin has only a sign, so all other bits go to the fine energy.
            excess = (bit - (c << BITRES)).max(0);
            bits[j] = bit - excess;
            ebits[j] = 0;
            fine_priority[j] = true;
        }
        // Bits above the cap go to the fine energy first, because `quant_all_bands` moves the
        // balance between shapes only.
        if excess > 0 {
            let extra_fine = (excess >> (stereo + BITRES)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * c) << BITRES;
            fine_priority[j] = extra_bits >= excess - balance;
            excess -= extra_bits;
        }
        balance = excess;
        debug_assert!(bits[j] >= 0);
        debug_assert!(ebits[j] >= 0);
    }
    for j in coded_bands..end {
        ebits[j] = bits[j] >> stereo >> BITRES;
        debug_assert!((c * ebits[j]) << BITRES == bits[j]);
        bits[j] = 0;
        fine_priority[j] = ebits[j] < 1;
    }
    Allocation {
        pulses: bits,
        fine_quant: ebits,
        fine_priority,
        coded_bands,
        balance,
        intensity,
        stereo_coding,
    }
}

/// Computes the bits of each band, and codes the parameters the decoder cannot derive.
///
/// The encoder passes its `choices`. `None` reads them from the packet. `offsets` holds the boost
/// of each band, `cap` the result of [`init_caps`], and all amounts are in eighths of a bit.
// Upstream C: celt/rate.c:clt_compute_allocation
pub(crate) fn compute_allocation(
    range: &BandRange<'_>,
    offsets: &[i32; MAX_BANDS],
    cap: &[i32; MAX_BANDS],
    alloc_trim: i32,
    total: i32,
    choices: Option<&AllocationChoices>,
    ec: &mut RangeCoder<'_>,
) -> Allocation {
    let &BandRange {
        mode: m,
        start,
        end,
        lm,
        channels,
    } = range;
    let c = channels as i32;
    let reserve_bit = |total: i32| if total >= 1 << BITRES { 1 << BITRES } else { 0 };
    let mut total = total.max(0);
    let skip_rsv = reserve_bit(total);
    total -= skip_rsv;
    let mut intensity_rsv = 0;
    let mut dual_stereo_rsv = 0;
    if channels == 2 {
        intensity_rsv = i32::from(LOG2_FRAC_TABLE[end - start]);
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = reserve_bit(total);
            total -= dual_stereo_rsv;
        }
    }
    let mut bits1 = [0; MAX_BANDS];
    let mut bits2 = [0; MAX_BANDS];
    let mut thresh = [0; MAX_BANDS];
    let mut trim_offset = [0; MAX_BANDS];
    let mut bins = [0; MAX_BANDS];
    for j in start..end {
        let width = m.band_width(j);
        bins[j] = c * width;
        // The last band with shape bits needs this many.
        thresh[j] = (c << BITRES).max((3 * width) << lm << BITRES >> 4);
        // The trim tilts the allocation. A band of one bin gets less, because a coarse energy for
        // each bin is worth more.
        trim_offset[j] =
            (bins[j] * (alloc_trim - 5 - lm) * (end - j - 1) as i32 * (1 << (lm + BITRES))) >> 6;
        if width << lm == 1 {
            trim_offset[j] -= c << BITRES;
        }
    }
    let nb_vectors = m.nb_alloc_vectors as usize;
    let (alloc_vectors, nb_ebands) = (m.alloc_vectors, m.nb_ebands);
    let vector = |index: usize| &alloc_vectors[index * nb_ebands..][..end];
    let vector_bits = |vector: &[u8], j: usize| {
        let bits = (bins[j] * i32::from(vector[j])) << lm >> 2;
        if bits > 0 {
            (bits + trim_offset[j]).max(0)
        } else {
            bits
        }
    };
    let mut lo = 1;
    let mut hi = nb_vectors - 1;
    while lo <= hi {
        let mut psum = 0;
        let mid = (lo + hi) >> 1;
        let mid_vector = vector(mid);
        let bits_of = |j: usize| vector_bits(mid_vector, j) + offsets[j];
        let mut bands = (start..end).rev();
        for j in bands.by_ref() {
            let bits = bits_of(j);
            if bits >= thresh[j] {
                psum += bits.min(cap[j]);
                break;
            } else if bits >= c << BITRES {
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
    }
    // `lo` is now the first vector that needs too many bits.
    let (low_vector, high_vector) = (vector(lo - 1), (lo < nb_vectors).then(|| vector(lo)));
    let mut skip_start = start;
    for j in start..end {
        let mut low_bits = vector_bits(low_vector, j);
        let mut high_bits = match high_vector {
            Some(vector) => vector_bits(vector, j),
            None => (cap[j] + trim_offset[j]).max(0),
        };
        if lo > 1 {
            low_bits += offsets[j];
        }
        high_bits += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits1[j] = low_bits;
        bits2[j] = (high_bits - low_bits).max(0);
    }

    interp_bits2pulses(
        range,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        skip_rsv,
        intensity_rsv,
        dual_stereo_rsv,
        choices,
        ec,
    )
}

/// Distribution of the depth after a depth of 0: 0, the cap, or another one.
// Upstream C: celt/rate.c:last_zero
#[cfg(feature = "qext")]
const LAST_ZERO: [u8; 3] = [64, 50, 0];
/// Distribution of the depth after one at the cap: 0, the cap, or another one.
// Upstream C: celt/rate.c:last_cap
#[cfg(feature = "qext")]
const LAST_CAP: [u8; 3] = [110, 60, 0];
/// Distribution of the depth after any other one: 0, the cap, the last one, or another one.
// Upstream C: celt/rate.c:last_other
#[cfg(feature = "qext")]
const LAST_OTHER: [u8; 4] = [120, 112, 70, 0];

impl RangeCoder<'_> {
    /// Codes the depth of a band in quarters of a bit. The context is the depth in `last`.
    // Upstream C: celt/rate.c:ec_enc_depth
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
        // The code has some redundancy, because this range includes `last` and `cap`.
        if sym == 3 {
            self.encode_uint((depth - 1) as u32, cap as u32);
        }
        *last = depth;
    }

    /// Reads a depth of [`Self::encode_depth`].
    // Upstream C: celt/rate.c:ec_dec_depth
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

/// Bands of the base mode and of QEXT.
#[cfg(feature = "qext")]
const MAX_EXTRA_BANDS: usize = MAX_BANDS + NB_QEXT_BANDS;

/// Most bits QEXT adds to each bin of a band.
#[cfg(feature = "qext")]
const MAX_DEPTH: i32 = 14;

/// Signal properties for the depth of each band.
#[cfg(feature = "qext")]
#[derive(Copy, Clone, Debug)]
pub struct DepthAnalysis<'a> {
    pub band_log_e: &'a [f32],
    pub qext_band_log_e: &'a [f32],
    pub tone: Tone,
}

/// Bits of the QEXT payload for each band of the base mode, then for each QEXT band.
#[cfg(feature = "qext")]
#[derive(Copy, Clone, Debug)]
pub struct ExtraAllocation {
    /// Bits for the shape of each band, in eighths.
    pub pulses: [i32; MAX_EXTRA_BANDS],
    /// Bits for the fine energy of each band, per channel.
    pub fine_quant: [i32; MAX_EXTRA_BANDS],
}

/// Computes the bits of each band in the QEXT payload, and codes their depths.
///
/// The encoder passes its `analysis`. `None` reads the depths from the packet.
/// `total` is in eighths of a bit.
// Upstream C: celt/rate.c:clt_compute_extra_allocation
#[cfg(feature = "qext")]
pub fn compute_extra_allocation(
    range: &BandRange<'_>,
    qext_range: Option<&BandRange<'_>>,
    analysis: Option<&DepthAnalysis<'_>>,
    total: i32,
    ec: &mut RangeCoder<'_>,
) -> ExtraAllocation {
    let &BandRange {
        mode: m,
        start,
        end,
        lm,
        channels,
    } = range;
    let c = channels as i32;
    let mut allocation = ExtraAllocation {
        pulses: [0; MAX_EXTRA_BANDS],
        fine_quant: [0; MAX_EXTRA_BANDS],
    };
    if total <= 0 {
        return allocation;
    }
    debug_assert!(qext_range.is_none() || end == m.nb_ebands);
    let qext_end = qext_range.map_or(0, |r| r.end);
    let tot_bands = end + qext_end;
    // The QEXT bands start after the base mode, so their limits count its bins too.
    let end_bin = qext_range.map_or(m.ebands[end], |r| r.mode.ebands[qext_end]);
    let tot_bins = i32::from(end_bin) - i32::from(m.ebands[start]);
    let tot_samples = (tot_bins * c) << lm;

    let mut depth = [0; MAX_EXTRA_BANDS];
    let mut last = 0;

    if let Some(analysis) = analysis {
        let mut flat_e = [0.0f32; MAX_EXTRA_BANDS];
        let mut min_arr = [0.0f32; MAX_EXTRA_BANDS];
        let mut ncoef = [0; MAX_EXTRA_BANDS];

        // The energies without the effects of the band width, `E_MEANS` and the pre-emphasis.
        let flat = |energy: f32, m: &CustomMode, band: usize, i: usize| {
            energy - 0.0625 * f32::from(m.log_n[band]) + E_MEANS[band]
                - 0.0062 * (i + 5) as f32 * (i + 5) as f32
        };
        for i in start..end {
            ncoef[i] = (m.band_width(i) * c) << lm;
            flat_e[i] = flat(analysis.band_log_e[i], m, i, i);
            if channels == 2 {
                let alt = flat(analysis.band_log_e[m.nb_ebands + i], m, i, i);
                if alt > flat_e[i] {
                    flat_e[i] = alt;
                }
            }
        }

        if let Some(r) = qext_range {
            // A budget of 3 bits for each of their bins gives the QEXT bands a depth of at least 1
            // bit, except in a frame with a low tone.
            let has_min_depth = total >= ((3 * c * r.mode.bins(0..qext_end)) << lm) << BITRES
                && (analysis.tone.toneishness < 0.98 || analysis.tone.freq > 1.33);
            for i in 0..qext_end {
                let eid = end + i;
                ncoef[eid] = (r.mode.band_width(i) * c) << lm;
                min_arr[eid] = if has_min_depth { 1.0 } else { 0.0 };
                flat_e[eid] = flat(analysis.qext_band_log_e[i], r.mode, i, eid);
                if channels == 2 {
                    let alt = flat(analysis.qext_band_log_e[NB_QEXT_BANDS + i], r.mode, i, eid);
                    if alt > flat_e[eid] {
                        flat_e[eid] = alt;
                    }
                }
            }
        }

        // The follower is a smooth envelope that changes by at most 6 dB from band to band.
        let mut follower = flat_e;
        if tot_bands - start >= 5 {
            for i in start + 2..tot_bands - 2 {
                follower[i] = median_of_5(&flat_e[i - 2..]);
            }
            follower[start] = follower[start + 2];
            follower[start + 1] = follower[start + 2];
            follower[tot_bands - 1] = follower[tot_bands - 3];
            follower[tot_bands - 2] = follower[tot_bands - 3];
        }
        for i in start + 1..tot_bands {
            follower[i] = follower[i].max(follower[i - 1] - 1.0);
        }
        for i in (start..tot_bands - 1).rev() {
            follower[i] = follower[i].max(follower[i + 1] - 1.0);
        }

        // The high bands get more depth. The envelope rises with them, or noise would spend most
        // bits there.
        for i in 0..qext_end {
            flat_e[end + i] = flat_e[end + i] + 4.0 + 0.3 * i as f32;
            follower[end + i] = follower[end + i] + 5.0 + 0.6 * i as f32;
        }
        for (i, boost) in (0..end).rev().zip([2.0, 1.2, 0.5, 0.25]) {
            flat_e[i] += boost;
            follower[i] += boost;
        }

        // More depth than this gives a resolution of over 20 bits, so all bands reach it first.
        let mut soft_cap = [0.0f32; MAX_EXTRA_BANDS];
        let mut sum: f32 = 0.0;
        for i in start..tot_bands {
            soft_cap[i] = (flat_e[i] + 9.0).min(MAX_DEPTH as f32).max(0.0);
            sum += ncoef[i] as f32 * soft_cap[i];
        }
        // The budget and the depths are in whole bits here.
        let total = (total >> BITRES) as f32;
        let mut encode_depth = |i: usize, bits: f32| {
            if ec.tell_frac() + 80 < ec.buffer_bits() << BITRES {
                // Upstream rounds with the double `.5`.
                depth[i] = float::floor(0.5 + f64::from(4.0 * bits)) as i32;
                ec.encode_depth(depth[i], 4 * MAX_DEPTH, &mut last);
            }
        };
        if sum <= total {
            // The bands that need any depth share the rest of the budget.
            let samples: i32 = (start..tot_bands)
                .filter(|&i| soft_cap[i] > 0.0)
                .map(|i| ncoef[i])
                .sum();
            let rest = (total - sum) / samples.max(1) as f32;
            for i in start..tot_bands {
                let bits = if soft_cap[i] > 0.0 {
                    (soft_cap[i] + rest).min(MAX_DEPTH as f32)
                } else {
                    soft_cap[i]
                };
                encode_depth(i, bits);
            }
        } else {
            // Noise loses its envelope, and a tone keeps its peaks.
            sum = 0.0;
            for i in start..tot_bands {
                flat_e[i] -= (1.0 - analysis.tone.toneishness) * follower[i];
                sum += ncoef[i] as f32 * flat_e[i];
            }
            // The depth of a band is its energy above a level, limited by `min_arr` and
            // `soft_cap`. Each pass moves the level closer to the one that spends the budget.
            let mut fill = (total + sum) / tot_samples as f32;
            let clamp = |i: usize, fill: f32| (flat_e[i] - fill).max(min_arr[i]).min(soft_cap[i]);
            for _ in 0..20 {
                sum = 0.0;
                for i in start..tot_bands {
                    sum += ncoef[i] as f32 * clamp(i, fill);
                }
                fill -= (total - sum) / tot_samples as f32;
            }
            for i in start..tot_bands {
                encode_depth(i, clamp(i, fill));
            }
        }
    } else {
        for i in start..tot_bands {
            if ec.tell_frac() + 80 < ec.buffer_bits() << BITRES {
                depth[i] = ec.decode_depth(4 * MAX_DEPTH, &mut last);
            }
        }
    }

    for i in start..tot_bands {
        let width = match qext_range {
            Some(r) if i >= end => r.mode.band_width(i - end),
            _ => m.band_width(i),
        };
        allocation.fine_quant[i] = (depth[i] + 3) >> 2;
        allocation.pulses[i] = (((width << lm) - 1) * c * depth[i] * (1 << BITRES) + 2) >> 2;
    }
    allocation
}

/// Returns the maximum rate for each band, in eighths of a bit.
///
/// At this rate we'll reliably use as many bits as we ask for.
// Upstream C: celt/celt.c:init_caps
#[must_use]
pub(crate) fn init_caps(range: &BandRange<'_>) -> [i32; MAX_BANDS] {
    let &BandRange {
        mode: m,
        lm,
        channels,
        ..
    } = range;
    let caps = &m.cache.caps[m.nb_ebands * (2 * lm as usize + channels - 1)..][..m.nb_ebands];
    let mut cap = [0; MAX_BANDS];
    for ((cap, &bits), limits) in cap.iter_mut().zip(caps).zip(m.ebands.windows(2)) {
        let width = i32::from(limits[1]) - i32::from(limits[0]);
        *cap = ((i32::from(bits) + 64) * channels as i32 * (width << lm)) >> 2;
    }
    cap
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
