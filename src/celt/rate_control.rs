//! Bits of a frame, and the encoder's choices of where they go.
//!
//! Upstream C: `celt/celt_encoder.c`

use std::{cmp, f64::consts::PI};

use crate::{
    arch::Arch,
    celt::{
        band_quantizer::StereoCoding,
        encoder::{AnalysisInfo, Encoder, MAX_BANDS},
        energy_quantizer::E_MEANS,
        math::{EPSILON, exp2, log2, median_of_5},
        mode::CustomMode,
        pitch::inner_prod,
        range_coder::BITRES,
        time_frequency::BlockSize,
    },
};

/// Upstream C: celt/celt_encoder.c:alloc_trim_analysis
#[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
pub(crate) fn alloc_trim_analysis(
    m: &CustomMode,
    x: &[f32],
    band_log_e: &[f32],
    end: i32,
    lm: i32,
    channels: i32,
    n0: i32,
    analysis: &AnalysisInfo,
    stereo_saving: &mut f32,
    tf_estimate: f32,
    intensity: i32,
    surround_trim: f32,
    equiv_rate: i32,
    _arch: Arch,
) -> i32 {
    let mut i: i32;
    let mut diff: f32 = 0 as f32;
    let mut c: i32;
    let mut trim_index: i32;
    let mut trim: f32 = 5.0f32;
    let log_xc: f32;
    let log_xc2: f32;
    if equiv_rate < 64000 {
        trim = 4.0f32;
    } else if equiv_rate < 80000 {
        let frac: i32 = (equiv_rate - 64000) >> 10;
        trim = 4.0f32 + 1.0f32 / 16.0f32 * frac as f32;
    }
    if channels == 2 {
        let mut sum: f32 = 0 as f32;
        let mut min_xc: f32;
        i = 0;
        while i < 8 {
            let band_off = (i32::from(m.ebands[i as usize]) << lm) as usize;
            let band_off2 = (n0 + (i32::from(m.ebands[i as usize]) << lm)) as usize;
            let band_len = ((i32::from(m.ebands[(i + 1) as usize])
                - i32::from(m.ebands[i as usize]))
                << lm) as usize;
            let partial: f32 = inner_prod(
                &x[band_off..band_off + band_len],
                &x[band_off2..band_off2 + band_len],
                band_len,
                _arch,
            );
            sum += partial;
            i += 1;
        }
        sum *= 1.0f32 / 8_f32;
        sum = if 1.0f32 < (sum).abs() {
            1.0f32
        } else {
            (sum).abs()
        };
        min_xc = sum;
        i = 8;
        while i < intensity {
            let band_off = (i32::from(m.ebands[i as usize]) << lm) as usize;
            let band_off2 = (n0 + (i32::from(m.ebands[i as usize]) << lm)) as usize;
            let band_len = ((i32::from(m.ebands[(i + 1) as usize])
                - i32::from(m.ebands[i as usize]))
                << lm) as usize;
            let partial_0: f32 = inner_prod(
                &x[band_off..band_off + band_len],
                &x[band_off2..band_off2 + band_len],
                band_len,
                _arch,
            );
            min_xc = if min_xc < (partial_0).abs() {
                min_xc
            } else {
                (partial_0).abs()
            };
            i += 1;
        }
        min_xc = if 1.0f32 < (min_xc).abs() {
            1.0f32
        } else {
            (min_xc).abs()
        };
        log_xc = log2(1.001f32 - sum * sum);
        log_xc2 = if 0.5f32 * log_xc > log2(1.001f32 - min_xc * min_xc) {
            0.5f32 * log_xc
        } else {
            log2(1.001f32 - min_xc * min_xc)
        };
        trim += if -4.0f32 > 0.75f32 * log_xc {
            -4.0f32
        } else {
            0.75f32 * log_xc
        };
        *stereo_saving = if *stereo_saving + 0.25f32 < -(0.5f32 * log_xc2) {
            *stereo_saving + 0.25f32
        } else {
            -(0.5f32 * log_xc2)
        };
    }
    c = 0;
    loop {
        i = 0;
        while i < end - 1 {
            diff += band_log_e[(i + c * m.nb_ebands as i32) as usize] * (2 + 2 * i - end) as f32;
            i += 1;
        }
        c += 1;
        if c >= channels {
            break;
        }
    }
    diff /= (channels * (end - 1)) as f32;
    trim -= if -2.0f32
        > (if 2.0f32 < (diff + 1.0f32) / 6_f32 {
            2.0f32
        } else {
            (diff + 1.0f32) / 6_f32
        }) {
        -2.0f32
    } else if 2.0f32 < (diff + 1.0f32) / 6_f32 {
        2.0f32
    } else {
        (diff + 1.0f32) / 6_f32
    };
    trim -= surround_trim;
    trim -= 2_f32 * tf_estimate;
    if analysis.valid {
        trim -= if -2.0f32
            > (if 2.0f32 < 2.0f32 * (analysis.tonality_slope + 0.05f32) {
                2.0f32
            } else {
                2.0f32 * (analysis.tonality_slope + 0.05f32)
            }) {
            -2.0f32
        } else if 2.0f32 < 2.0f32 * (analysis.tonality_slope + 0.05f32) {
            2.0f32
        } else {
            2.0f32 * (analysis.tonality_slope + 0.05f32)
        };
    }
    trim_index = (0.5f32 + trim).floor() as i32;
    trim_index = if 0 > (if (10) < trim_index { 10 } else { trim_index }) {
        0
    } else if (10) < trim_index {
        10
    } else {
        trim_index
    };
    trim_index
}

/// Returns the stereo coding that takes fewer bits, by the magnitudes of the low bands.
///
/// Upstream C: celt/celt_encoder.c:stereo_analysis
#[must_use]
pub(crate) fn stereo_analysis(m: &CustomMode, x: &[f32], lm: i32, n0: i32) -> StereoCoding {
    let mut i: i32;
    let mut thetas: i32;
    let mut sum_lr: f32 = EPSILON;
    let mut sum_ms: f32 = EPSILON;
    i = 0;
    while i < 13 {
        let mut j: i32;
        j = i32::from(m.ebands[i as usize]) << lm;
        while j < i32::from(m.ebands[(i + 1) as usize]) << lm {
            let l: f32 = x[j as usize];
            let r: f32 = x[(n0 + j) as usize];
            let m_ch: f32 = l + r;
            let s_ch: f32 = l - r;
            sum_lr += (l).abs() + (r).abs();
            sum_ms += (m_ch).abs() + (s_ch).abs();
            j += 1;
        }
        i += 1;
    }
    #[allow(clippy::approx_constant, reason = "C writes 1/sqrt(2) as 0.707107")]
    let frac_1_sqrt_2 = 0.707107f32;
    sum_ms *= frac_1_sqrt_2;
    thetas = 13;
    if lm <= 1 {
        thetas -= 8;
    }
    if ((i32::from(m.ebands[13]) << (lm + 1)) + thetas) as f32 * sum_ms
        > (i32::from(m.ebands[13]) << (lm + 1)) as f32 * sum_lr
    {
        StereoCoding::Dual
    } else {
        StereoCoding::Joint
    }
}

/// Upstream C: celt/celt_encoder.c:median_of_3
fn median_of_3(x: &[f32]) -> f32 {
    let t0: f32;
    let t1: f32;

    if x[0] > x[1] {
        t0 = x[1];
        t1 = x[0];
    } else {
        t0 = x[0];
        t1 = x[1];
    }
    let t2: f32 = x[2];
    if t1 < t2 {
        t1
    } else if t0 < t2 {
        t2
    } else {
        t0
    }
}

/// Whether the pitch of a frame follows from the one before.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PitchTrack {
    Steady,
    Changed,
}

impl Encoder {
    /// Returns the largest band energy above the noise floor, and the total of the boosts in eighths
    /// of a bit. Writes the boost of each band to `offsets`.
    ///
    /// Upstream C: celt/celt_encoder.c:dynalloc_analysis
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    pub(crate) fn dynalloc_analysis(
        &self,
        band_log_e: &[f32],
        band_log_e2: &[f32],
        end: i32,
        offsets: &mut [i32],
        block_size: BlockSize,
        lm: i32,
        effective_bytes: i32,
        surround_dynalloc: &[f32],
        importance: &mut [i32],
        spread_weight: &mut [i32],
        tone_freq: f32,
        toneishness: f32,
    ) -> (f32, i32) {
        #[cfg(feature = "qext")]
        let qext_scale = self.qext_scale;
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;
        let (old_band_e, analysis) = (&self.old_band_e, &self.analysis);
        let (ebands, log_n) = (self.mode.ebands, self.mode.log_n);
        let nb_ebands = self.mode.nb_ebands as i32;
        let (start, channels) = (self.start, self.stream_channels);
        let is_transient = block_size == BlockSize::Short;
        let mut i: i32;
        let mut c: i32;
        let mut tot_boost: i32 = 0;
        let mut max_depth: f32;
        let mut follower = [0.0f32; 2 * MAX_BANDS];
        let mut noise_floor = [0.0f32; MAX_BANDS];
        offsets[..nb_ebands as usize].fill(0);
        max_depth = -31.9f32;
        i = 0;
        while i < end {
            noise_floor[i as usize] =
                0.0625f32 * f32::from(log_n[i as usize]) + 0.5f32 + (9 - self.lsb_depth) as f32
                    - E_MEANS[i as usize]
                    + 0.0062f32 * (i + 5) as f32 * (i + 5) as f32;
            i += 1;
        }
        c = 0;
        loop {
            i = 0;
            while i < end {
                max_depth = if max_depth
                    > band_log_e[(c * nb_ebands + i) as usize] - noise_floor[i as usize]
                {
                    max_depth
                } else {
                    band_log_e[(c * nb_ebands + i) as usize] - noise_floor[i as usize]
                };
                i += 1;
            }
            c += 1;
            if c >= channels {
                break;
            }
        }
        let mut mask = [0.0f32; MAX_BANDS];
        let mut sig = [0.0f32; MAX_BANDS];
        i = 0;
        while i < end {
            mask[i as usize] = band_log_e[i as usize] - noise_floor[i as usize];
            i += 1;
        }
        if channels == 2 {
            i = 0;
            while i < end {
                mask[i as usize] = if mask[i as usize]
                    > band_log_e[(nb_ebands + i) as usize] - noise_floor[i as usize]
                {
                    mask[i as usize]
                } else {
                    band_log_e[(nb_ebands + i) as usize] - noise_floor[i as usize]
                };
                i += 1;
            }
        }
        sig[..end as usize].copy_from_slice(&mask[..end as usize]);
        i = 1;
        while i < end {
            mask[i as usize] = if mask[i as usize] > mask[(i - 1) as usize] - 2.0f32 {
                mask[i as usize]
            } else {
                mask[(i - 1) as usize] - 2.0f32
            };
            i += 1;
        }
        i = end - 2;
        while i >= 0 {
            mask[i as usize] = if mask[i as usize] > mask[(i + 1) as usize] - 3.0f32 {
                mask[i as usize]
            } else {
                mask[(i + 1) as usize] - 3.0f32
            };
            i -= 1;
        }
        i = 0;
        while i < end {
            let smr: f32 = sig[i as usize]
                - (if (if 0 as f32 > max_depth - 12.0f32 {
                    0 as f32
                } else {
                    max_depth - 12.0f32
                }) > mask[i as usize]
                {
                    if 0 as f32 > max_depth - 12.0f32 {
                        0 as f32
                    } else {
                        max_depth - 12.0f32
                    }
                } else {
                    mask[i as usize]
                });
            let shift: i32 = if (5)
                < (if 0 > -((0.5f32 + smr).floor() as i32) {
                    0
                } else {
                    -((0.5f32 + smr).floor() as i32)
                }) {
                5
            } else if 0 > -((0.5f32 + smr).floor() as i32) {
                0
            } else {
                -((0.5f32 + smr).floor() as i32)
            };
            spread_weight[i as usize] = 32 >> shift;
            i += 1;
        }
        // There are at most 21 bands, so the buffer is on the stack.
        let mut band_log_e3 = [0.0_f32; MAX_BANDS];
        if effective_bytes >= (30 + 5 * lm) && !self.lfe {
            let mut last: i32 = 0;
            c = 0;
            loop {
                let mut tmp: f32;
                let fb = (c * nb_ebands) as usize;
                band_log_e3[..end as usize].copy_from_slice(&band_log_e2[fb..fb + end as usize]);
                if lm == 0 {
                    // For 2.5 ms frames, the first 8 bands have just one bin, so the
                    // energy is highly unreliable (high variance). For that reason,
                    // we take the max with the previous energy so that at least 2 bins
                    // are getting used.
                    for i in 0..cmp::min(8, end as usize) {
                        band_log_e3[i] = if band_log_e2[(c * nb_ebands) as usize + i]
                            > old_band_e[(c * nb_ebands) as usize + i]
                        {
                            band_log_e2[(c * nb_ebands) as usize + i]
                        } else {
                            old_band_e[(c * nb_ebands) as usize + i]
                        };
                    }
                }
                follower[fb] = band_log_e3[0];
                i = 1;
                while i < end {
                    if band_log_e3[i as usize] > band_log_e3[(i - 1) as usize] + 0.5f32 {
                        last = i;
                    }
                    follower[fb + i as usize] =
                        if follower[fb + (i - 1) as usize] + 1.5f32 < band_log_e3[i as usize] {
                            follower[fb + (i - 1) as usize] + 1.5f32
                        } else {
                            band_log_e3[i as usize]
                        };
                    i += 1;
                }
                i = last - 1;
                while i >= 0 {
                    follower[fb + i as usize] = if follower[fb + i as usize]
                        < (if follower[fb + (i + 1) as usize] + 2.0f32 < band_log_e3[i as usize] {
                            follower[fb + (i + 1) as usize] + 2.0f32
                        } else {
                            band_log_e3[i as usize]
                        }) {
                        follower[fb + i as usize]
                    } else if follower[fb + (i + 1) as usize] + 2.0f32 < band_log_e3[i as usize] {
                        follower[fb + (i + 1) as usize] + 2.0f32
                    } else {
                        band_log_e3[i as usize]
                    };
                    i -= 1;
                }
                let offset: f32 = 1.0f32;
                i = 2;
                while i < end - 2 {
                    let med =
                        median_of_5(&band_log_e3[(i - 2) as usize..(i + 3) as usize]) - offset;
                    follower[fb + i as usize] = if follower[fb + i as usize] > med {
                        follower[fb + i as usize]
                    } else {
                        med
                    };
                    i += 1;
                }
                tmp = median_of_3(&band_log_e3[0..3]) - offset;
                follower[fb] = if follower[fb] > tmp {
                    follower[fb]
                } else {
                    tmp
                };
                follower[fb + 1] = if follower[fb + 1] > tmp {
                    follower[fb + 1]
                } else {
                    tmp
                };
                tmp = median_of_3(&band_log_e3[(end - 3) as usize..end as usize]) - offset;
                follower[fb + (end - 2) as usize] = if follower[fb + (end - 2) as usize] > tmp {
                    follower[fb + (end - 2) as usize]
                } else {
                    tmp
                };
                follower[fb + (end - 1) as usize] = if follower[fb + (end - 1) as usize] > tmp {
                    follower[fb + (end - 1) as usize]
                } else {
                    tmp
                };
                i = 0;
                while i < end {
                    follower[fb + i as usize] =
                        if follower[fb + i as usize] > noise_floor[i as usize] {
                            follower[fb + i as usize]
                        } else {
                            noise_floor[i as usize]
                        };
                    i += 1;
                }
                c += 1;
                if c >= channels {
                    break;
                }
            }
            if channels == 2 {
                i = start;
                while i < end {
                    follower[(nb_ebands + i) as usize] =
                        if follower[(nb_ebands + i) as usize] > follower[i as usize] - 4.0f32 {
                            follower[(nb_ebands + i) as usize]
                        } else {
                            follower[i as usize] - 4.0f32
                        };
                    follower[i as usize] =
                        if follower[i as usize] > follower[(nb_ebands + i) as usize] - 4.0f32 {
                            follower[i as usize]
                        } else {
                            follower[(nb_ebands + i) as usize] - 4.0f32
                        };
                    follower[i as usize] = 0.5f32
                        * ((if 0 as f32 > band_log_e[i as usize] - follower[i as usize] {
                            0 as f32
                        } else {
                            band_log_e[i as usize] - follower[i as usize]
                        }) + (if 0 as f32
                            > band_log_e[(nb_ebands + i) as usize]
                                - follower[(nb_ebands + i) as usize]
                        {
                            0 as f32
                        } else {
                            band_log_e[(nb_ebands + i) as usize]
                                - follower[(nb_ebands + i) as usize]
                        }));
                    i += 1;
                }
            } else {
                i = start;
                while i < end {
                    follower[i as usize] =
                        if 0 as f32 > band_log_e[i as usize] - follower[i as usize] {
                            0 as f32
                        } else {
                            band_log_e[i as usize] - follower[i as usize]
                        };
                    i += 1;
                }
            }
            i = start;
            while i < end {
                follower[i as usize] = if follower[i as usize] > surround_dynalloc[i as usize] {
                    follower[i as usize]
                } else {
                    surround_dynalloc[i as usize]
                };
                i += 1;
            }
            i = start;
            while i < end {
                importance[i as usize] = (0.5f32
                    + 13.0
                        * exp2(if follower[i as usize] < 4.0f32 {
                            follower[i as usize]
                        } else {
                            4.0f32
                        }))
                .floor() as i32;
                i += 1;
            }
            if (!self.vbr || self.constrained_vbr) && !is_transient {
                i = start;
                while i < end {
                    follower[i as usize] *= 0.5f32;
                    i += 1;
                }
            }
            i = start;
            while i < end {
                if i < 8 {
                    follower[i as usize] *= 2_f32;
                }
                if i >= 12 {
                    follower[i as usize] *= 0.5f32;
                }
                i += 1;
            }
            // Compensate for Opus' under-allocation on tones.
            if toneishness > 0.98 {
                // C multiplies in float, then divides by `M_PI` in double.
                let freq_bin =
                    (0.5 + f64::from(qext_scale as f32 * tone_freq * 120.0) / PI).floor() as i32;
                for i in start..end {
                    if freq_bin >= i32::from(ebands[i as usize])
                        && freq_bin <= i32::from(ebands[(i + 1) as usize])
                    {
                        follower[i as usize] += 2.0;
                    }
                    if freq_bin >= i32::from(ebands[i as usize]) - 1
                        && freq_bin <= i32::from(ebands[(i + 1) as usize]) + 1
                    {
                        follower[i as usize] += 1.0;
                    }
                    if freq_bin >= i32::from(ebands[i as usize]) - 2
                        && freq_bin <= i32::from(ebands[(i + 1) as usize]) + 2
                    {
                        follower[i as usize] += 1.0;
                    }
                    if freq_bin >= i32::from(ebands[i as usize]) - 3
                        && freq_bin <= i32::from(ebands[(i + 1) as usize]) + 3
                    {
                        follower[i as usize] += 0.5;
                    }
                }
                if freq_bin >= i32::from(ebands[end as usize]) {
                    follower[(end - 1) as usize] += 2.0;
                    follower[(end - 2) as usize] += 1.0;
                }
            }
            if analysis.valid {
                i = start;
                while i < (if (19) < end { 19 } else { end }) {
                    follower[i as usize] +=
                        1.0f32 / 64.0f32 * i32::from(analysis.leak_boost[i as usize]) as f32;
                    i += 1;
                }
            }
            i = start;
            while i < end {
                let boost: i32;

                follower[i as usize] = if follower[i as usize] < 4_f32 {
                    follower[i as usize]
                } else {
                    4_f32
                };
                let width: i32 = (channels
                    * (i32::from(ebands[(i + 1) as usize]) - i32::from(ebands[i as usize])))
                    << lm;
                let boost_bits: i32 = if width < 6 {
                    boost = follower[i as usize] as i32;
                    (boost * width) << BITRES
                } else if width > 48 {
                    boost = (follower[i as usize] * 8_f32) as i32;
                    ((boost * width) << BITRES) / 8
                } else {
                    boost = (follower[i as usize] * width as f32 / 6_f32) as i32;
                    (boost * 6) << BITRES
                };
                if (!self.vbr || self.constrained_vbr && !is_transient)
                    && (tot_boost + boost_bits) >> BITRES >> 3 > 2 * effective_bytes / 3
                {
                    let cap: i32 = (2 * effective_bytes / 3) << BITRES << 3;
                    offsets[i as usize] = cap - tot_boost;
                    tot_boost = cap;
                    break;
                } else {
                    offsets[i as usize] = boost;
                    tot_boost += boost_bits;
                    i += 1;
                }
            }
        } else {
            i = start;
            while i < end {
                importance[i as usize] = 13;
                i += 1;
            }
        }
        (max_depth, tot_boost)
    }

    /// Returns the target size of a frame in eighths of a bit.
    ///
    /// `surround_masking` is present if the encoder has a surround mask.
    ///
    /// Upstream C: celt/celt_encoder.c:compute_vbr
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    #[must_use]
    pub(crate) fn compute_vbr(
        &self,
        base_target: i32,
        lm: i32,
        bitrate: i32,
        tot_boost: i32,
        tf_estimate: f32,
        pitch: PitchTrack,
        max_depth: f32,
        surround_masking: Option<f32>,
        temporal_vbr: f32,
    ) -> i32 {
        let (mode, analysis) = (self.mode, &self.analysis);
        let (channels, intensity) = (self.stream_channels, self.intensity);
        // The target rate in 8th bits per frame.
        let mut target: i32;
        let mut coded_bins: i32;

        let ebands = &mode.ebands;
        let nb_ebands: i32 = mode.nb_ebands as i32;
        let coded_bands: i32 = if self.last_coded_bands != 0 {
            self.last_coded_bands
        } else {
            nb_ebands
        };
        coded_bins = i32::from(ebands[coded_bands as usize]) << lm;
        if channels == 2 {
            coded_bins += i32::from(
                ebands[(if intensity < coded_bands {
                    intensity
                } else {
                    coded_bands
                }) as usize],
            ) << lm;
        }
        target = base_target;
        if analysis.valid && f64::from(analysis.activity) < 0.4f64 {
            target -= ((coded_bins << BITRES) as f32 * (0.4f32 - analysis.activity)) as i32;
        }
        // Stereo savings.
        if channels == 2 {
            let coded_stereo_bands: i32 = if intensity < coded_bands {
                intensity
            } else {
                coded_bands
            };
            let coded_stereo_dof: i32 =
                (i32::from(ebands[coded_stereo_bands as usize]) << lm) - coded_stereo_bands;
            // Maximum fraction of bits we can save if the signal is effectively mono.
            let max_frac: f32 = 0.8f32 * coded_stereo_dof as f32 / coded_bins as f32;
            let stereo_saving = if self.stereo_saving < 1.0f32 {
                self.stereo_saving
            } else {
                1.0f32
            };
            target -= (if (max_frac * target as f32)
                < (stereo_saving - 0.1f32) * (coded_stereo_dof << 3) as f32
            {
                max_frac * target as f32
            } else {
                (stereo_saving - 0.1f32) * (coded_stereo_dof << 3) as f32
            }) as i32;
        }
        // Boost according to dynalloc (minus average calibration term).
        target += tot_boost - ((19) << lm);
        // Apply transient boost, compensating for average boost.
        let tf_calibration: f32 = 0.044f32;
        target += ((tf_estimate - tf_calibration) * target as f32) as i32;
        if analysis.valid && !self.lfe {
            let mut tonal_target: i32;

            // Tonality boost (compensating for the average).
            let tonal: f32 = (if 0.0f32 > analysis.tonality - 0.15f32 {
                0.0f32
            } else {
                analysis.tonality - 0.15f32
            }) - 0.12f32;
            tonal_target = target + ((coded_bins << BITRES) as f32 * 1.2f32 * tonal) as i32;
            if pitch == PitchTrack::Changed {
                tonal_target += ((coded_bins << BITRES) as f32 * 0.8f32) as i32;
            }
            target = tonal_target;
        }
        if let Some(surround_masking) = surround_masking
            && !self.lfe
        {
            let surround_target: i32 =
                target + (surround_masking * (coded_bins << 3) as f32) as i32;
            target = if target / 4 > surround_target {
                target / 4
            } else {
                surround_target
            };
        }
        let mut floor_depth: i32;

        #[cfg(not(feature = "qext"))]
        let bins: i32 = i32::from(ebands[(nb_ebands - 2) as usize]) << lm;
        #[cfg(feature = "qext")]
        let bins: i32 = if self.enable_qext {
            mode.short_mdct_size << lm
        } else {
            i32::from(ebands[(nb_ebands - 2) as usize]) << lm
        };
        floor_depth = (((channels * bins) << 3) as f32 * max_depth) as i32;
        floor_depth = if floor_depth > target >> 2 {
            floor_depth
        } else {
            target >> 2
        };
        target = if target < floor_depth {
            target
        } else {
            floor_depth
        };
        // Make VBR less aggressive for constrained VBR because we cannot sustain
        // long high-rate excursions.
        if (surround_masking.is_none() || self.lfe) && self.constrained_vbr {
            target = base_target + (0.67f32 * (target - base_target) as f32) as i32;
        }
        if surround_masking.is_none() && tf_estimate < 0.2f32 {
            let amount: f32 = 0.0000031f32
                * (if 0
                    > (if (32000) < 96000 - bitrate {
                        32000
                    } else {
                        96000 - bitrate
                    })
                {
                    0
                } else if (32000) < 96000 - bitrate {
                    32000
                } else {
                    96000 - bitrate
                }) as f32;
            let tvbr_factor: f32 = temporal_vbr * amount;
            target += (tvbr_factor * target as f32) as i32;
        }
        // Don't allow more than doubling the base target.
        target = if 2 * base_target < target {
            2 * base_target
        } else {
            target
        };
        target
    }
}

/// Upstream C: celt/celt.h:bits_to_bitrate
#[inline]
#[must_use]
pub(crate) fn bits_to_bitrate(bits: u32, fs: u32, frame_size: usize) -> u32 {
    bits * (6 * fs / frame_size as u32) / 6
}

/// Upstream C: celt/celt.h:bitrate_to_bits
#[inline]
#[must_use]
pub(crate) fn bitrate_to_bits(bitrate: u32, fs: u32, frame_size: usize) -> u32 {
    bitrate * 6 / (6 * fs / frame_size as u32)
}
