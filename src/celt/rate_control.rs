//! Bits of a frame, and the encoder's choices of where they go.
// Upstream C: `celt/celt_encoder.c`

use core::f64::consts::PI;

use crate::{
    celt::{
        band_quantizer::StereoCoding,
        encoder::{Encoder, MAX_BANDS},
        energy_quantizer::E_MEANS,
        math::{EPSILON, exp2, log2, median_of_5},
        mode::{BandRange, CustomMode},
        pitch::{inner_prod, max32, min32},
        range_coder::BITRES,
        time_frequency::BlockSize,
        tone::Tone,
    },
    float,
};

/// Returns the stereo coding that takes fewer bits in the 13 lowest bands.
///
/// This uses the L1 norm to model the entropy of the L/R signal vs the M/S
/// signal.
// Upstream C: celt/celt_encoder.c:stereo_analysis
#[must_use]
pub(crate) fn stereo_analysis(m: &CustomMode, x: &[f32], lm: i32) -> StereoCoding {
    let mut thetas: i32;
    // The L1 norm models the bits a signal takes.
    let mut sum_lr: f32 = EPSILON;
    let mut sum_ms: f32 = EPSILON;
    let bins = (m.ebands[13] as usize) << lm;
    let (left, right) = x.split_at(x.len() / 2);
    for (&l, &r) in left[..bins].iter().zip(&right[..bins]) {
        sum_lr += l.abs() + r.abs();
        sum_ms += (l + r).abs() + (l - r).abs();
    }
    #[allow(clippy::approx_constant, reason = "C writes 1/sqrt(2) as 0.707107")]
    let frac_1_sqrt_2 = 0.707107f32;
    sum_ms *= frac_1_sqrt_2;
    // The angle of a band is a degree of freedom, except for the lower 8 bands up to 5 ms.
    thetas = 13;
    if lm <= 1 {
        thetas -= 8;
    }
    let bins = bins as i32;
    if (2 * bins + thetas) as f32 * sum_ms > (2 * bins) as f32 * sum_lr {
        StereoCoding::Dual
    } else {
        StereoCoding::Joint
    }
}

/// Returns the median of the first 3 values.
// Upstream C: celt/celt_encoder.c:median_of_3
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

/// Result of [`Encoder::dynalloc_analysis`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct DynamicAllocation {
    /// Largest band energy above the noise floor.
    pub max_depth: f32,
    /// Number of boost steps the packet codes for each band.
    pub offsets: [i32; MAX_BANDS],
    /// Sum of all boosts, in eighths of a bit.
    pub tot_boost: i32,
    /// Weight of each band in the choice of the time-frequency resolution.
    pub importance: [i32; MAX_BANDS],
    /// Weight of each band in the choice of the spreading.
    pub spread_weight: [i32; MAX_BANDS],
}

impl Encoder {
    /// Returns the allocation trim, from 0 to 10, and updates `stereo_saving`.
    ///
    /// A higher trim gives more bits to the low bands.
    // Upstream C: celt/celt_encoder.c:alloc_trim_analysis
    pub(crate) fn alloc_trim_analysis(
        &mut self,
        range: &BandRange<'_>,
        x: &[f32],
        band_log_e: &[f32],
        tf_estimate: f32,
        surround_trim: f32,
        equiv_rate: i32,
    ) -> i32 {
        let &BandRange {
            mode: m,
            end,
            lm,
            channels,
            ..
        } = range;
        let analysis = &self.analysis;
        let mut diff: f32 = 0 as f32;
        let mut trim_index: i32;
        let mut trim: f32 = 5.0f32;
        let log_xc: f32;
        let log_xc2: f32;
        // A smaller trim seems to help at low bitrates.
        if equiv_rate < 64000 {
            trim = 4.0f32;
        } else if equiv_rate < 80000 {
            let frac: i32 = (equiv_rate - 64000) >> 10;
            trim = 4.0f32 + 1.0f32 / 16.0f32 * frac as f32;
        }
        if channels == 2 {
            let (left, right) = x.split_at(x.len() / 2);
            let correlation = |band: usize| {
                let bins = (m.ebands[band] as usize) << lm..(m.ebands[band + 1] as usize) << lm;
                inner_prod(
                    &left[bins.clone()],
                    &right[bins.clone()],
                    bins.len(),
                    self.arch,
                )
            };
            let mut sum: f32 = 0 as f32;
            let mut min_xc: f32;
            for i in 0..8 {
                let partial: f32 = correlation(i);
                sum += partial;
            }
            sum *= 1.0f32 / 8_f32;
            sum = if 1.0f32 < (sum).abs() {
                1.0f32
            } else {
                (sum).abs()
            };
            min_xc = sum;
            for i in 8..self.intensity {
                let partial_0: f32 = correlation(i);
                min_xc = if min_xc < (partial_0).abs() {
                    min_xc
                } else {
                    (partial_0).abs()
                };
            }
            min_xc = if 1.0f32 < (min_xc).abs() {
                1.0f32
            } else {
                (min_xc).abs()
            };
            // The savings of mid-side coding, by the mean correlation of the 8 lowest bands and by
            // the smallest correlation.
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
            self.stereo_saving = if self.stereo_saving + 0.25f32 < -(0.5f32 * log_xc2) {
                self.stereo_saving + 0.25f32
            } else {
                -(0.5f32 * log_xc2)
            };
        }
        for c in 0..channels {
            for i in 0..end - 1 {
                diff += band_log_e[i + c * m.nb_ebands] * (2 + 2 * i as i32 - end as i32) as f32;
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
        trim_index = float::floorf(0.5f32 + trim) as i32;
        trim_index = if 0 > (if (10) < trim_index { 10 } else { trim_index }) {
            0
        } else if (10) < trim_index {
            10
        } else {
            trim_index
        };
        trim_index
    }

    /// Finds the bands that need more bits than the allocation gives them.
    // Upstream C: celt/celt_encoder.c:dynalloc_analysis
    #[must_use]
    pub(crate) fn dynalloc_analysis(
        &self,
        range: &BandRange<'_>,
        band_log_e: &[f32],
        band_log_e2: &[f32],
        block_size: BlockSize,
        effective_bytes: i32,
        surround_dynalloc: &[f32],
        tone: Tone,
    ) -> DynamicAllocation {
        let &BandRange {
            mode,
            start,
            end,
            lm,
            channels,
        } = range;
        #[cfg(feature = "qext")]
        let qext_scale = self.qext_scale;
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;
        let (old_band_e, analysis) = (&self.old_band_e, &self.analysis);
        let (ebands, log_n, nb_ebands) = (mode.ebands, mode.log_n, mode.nb_ebands);
        let is_transient = block_size == BlockSize::Short;
        let mut offsets = [0; MAX_BANDS];
        let mut importance = [0; MAX_BANDS];
        let mut spread_weight = [0; MAX_BANDS];
        let mut tot_boost: i32 = 0;
        let mut max_depth: f32;
        let mut follower = [0.0f32; 2 * MAX_BANDS];
        let mut noise_floor = [0.0f32; MAX_BANDS];
        max_depth = -31.9f32;
        // The noise floor depends on the band width, the sample depth, `E_MEANS` and the
        // pre-emphasis. The square approximates the pre-emphasis on the Bark scale.
        for i in 0..end {
            noise_floor[i] =
                0.0625f32 * f32::from(log_n[i]) + 0.5f32 + (9 - i32::from(self.lsb_depth)) as f32
                    - E_MEANS[i]
                    + 0.0062f32 * (i + 5) as f32 * (i + 5) as f32;
        }
        for c in 0..channels {
            for i in 0..end {
                max_depth = if max_depth > band_log_e[c * nb_ebands + i] - noise_floor[i] {
                    max_depth
                } else {
                    band_log_e[c * nb_ebands + i] - noise_floor[i]
                };
            }
        }
        // A simple masking model keeps masked bands out of the choice of the spreading.
        let mut mask = [0.0f32; MAX_BANDS];
        let mut sig = [0.0f32; MAX_BANDS];
        for i in 0..end {
            mask[i] = band_log_e[i] - noise_floor[i];
        }
        if channels == 2 {
            for i in 0..end {
                mask[i] = if mask[i] > band_log_e[nb_ebands + i] - noise_floor[i] {
                    mask[i]
                } else {
                    band_log_e[nb_ebands + i] - noise_floor[i]
                };
            }
        }
        sig[..end].copy_from_slice(&mask[..end]);
        // A load overlapping the last store waits for it, so the loops carry the value in a local.
        let mut carried = mask[0];
        for mask in &mut mask[1..end] {
            carried = max32(*mask, carried - 2.0f32);
            *mask = carried;
        }
        for mask in mask[..end - 1].iter_mut().rev() {
            carried = max32(*mask, carried - 3.0f32);
            *mask = carried;
        }
        for i in 0..end {
            // The mask is at most 72 dB below the peak, and not below the noise floor.
            let smr: f32 = sig[i]
                - (if (if 0 as f32 > max_depth - 12.0f32 {
                    0 as f32
                } else {
                    max_depth - 12.0f32
                }) > mask[i]
                {
                    if 0 as f32 > max_depth - 12.0f32 {
                        0 as f32
                    } else {
                        max_depth - 12.0f32
                    }
                } else {
                    mask[i]
                });
            let shift: i32 = if (5)
                < (if 0 > -(float::floorf(0.5f32 + smr) as i32) {
                    0
                } else {
                    -(float::floorf(0.5f32 + smr) as i32)
                }) {
                5
            } else if 0 > -(float::floorf(0.5f32 + smr) as i32) {
                0
            } else {
                -(float::floorf(0.5f32 + smr) as i32)
            };
            spread_weight[i] = 32 >> shift;
        }
        // There are at most 21 bands, so the buffer is on the stack.
        let mut band_log_e3 = [0.0_f32; MAX_BANDS];
        // Boosts could exceed a smaller budget. They start at 18 kb/s in frames of 20 ms, and at
        // 96 kb/s in frames of 2.5 ms.
        if effective_bytes >= (30 + 5 * lm) && !self.lfe {
            let mut last = 0;
            for c in 0..channels {
                let mut tmp: f32;
                let fb = c * nb_ebands;
                band_log_e3[..end].copy_from_slice(&band_log_e2[fb..fb + end]);
                if lm == 0 {
                    // For 2.5 ms frames, the first 8 bands have just one bin, so the
                    // energy is highly unreliable (high variance). For that reason,
                    // we take the max with the previous energy so that at least 2 bins
                    // are getting used.
                    for i in 0..end.min(8) {
                        band_log_e3[i] = if band_log_e2[fb + i] > old_band_e[fb + i] {
                            band_log_e2[fb + i]
                        } else {
                            old_band_e[fb + i]
                        };
                    }
                }
                let mut carried = band_log_e3[0];
                follower[fb] = carried;
                // Only the bands up to the last rise of 3 dB limit those below them. Otherwise,
                // bandlimited signals cause problems.
                for i in 1..end {
                    if band_log_e3[i] > band_log_e3[i - 1] + 0.5f32 {
                        last = i;
                    }
                    carried = min32(carried + 1.5f32, band_log_e3[i]);
                    follower[fb + i] = carried;
                }
                let mut carried = follower[fb + last];
                for i in (0..last).rev() {
                    carried = min32(follower[fb + i], min32(carried + 2.0f32, band_log_e3[i]));
                    follower[fb + i] = carried;
                }
                // A median filter avoids needless boosts. A higher offset reduces its effect.
                let offset: f32 = 1.0f32;
                for i in 2..end - 2 {
                    let med = median_of_5(&band_log_e3[i - 2..i + 3]) - offset;
                    follower[fb + i] = if follower[fb + i] > med {
                        follower[fb + i]
                    } else {
                        med
                    };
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
                tmp = median_of_3(&band_log_e3[end - 3..end]) - offset;
                follower[fb + end - 2] = if follower[fb + end - 2] > tmp {
                    follower[fb + end - 2]
                } else {
                    tmp
                };
                follower[fb + end - 1] = if follower[fb + end - 1] > tmp {
                    follower[fb + end - 1]
                } else {
                    tmp
                };
                for i in 0..end {
                    follower[fb + i] = if follower[fb + i] > noise_floor[i] {
                        follower[fb + i]
                    } else {
                        noise_floor[i]
                    };
                }
            }
            if channels == 2 {
                // Each channel masks the other one 24 dB below itself.
                for i in start..end {
                    follower[nb_ebands + i] = if follower[nb_ebands + i] > follower[i] - 4.0f32 {
                        follower[nb_ebands + i]
                    } else {
                        follower[i] - 4.0f32
                    };
                    follower[i] = if follower[i] > follower[nb_ebands + i] - 4.0f32 {
                        follower[i]
                    } else {
                        follower[nb_ebands + i] - 4.0f32
                    };
                    follower[i] = 0.5f32
                        * ((if 0 as f32 > band_log_e[i] - follower[i] {
                            0 as f32
                        } else {
                            band_log_e[i] - follower[i]
                        }) + (if 0 as f32 > band_log_e[nb_ebands + i] - follower[nb_ebands + i] {
                            0 as f32
                        } else {
                            band_log_e[nb_ebands + i] - follower[nb_ebands + i]
                        }));
                }
            } else {
                for i in start..end {
                    follower[i] = if 0 as f32 > band_log_e[i] - follower[i] {
                        0 as f32
                    } else {
                        band_log_e[i] - follower[i]
                    };
                }
            }
            for i in start..end {
                follower[i] = if follower[i] > surround_dynalloc[i] {
                    follower[i]
                } else {
                    surround_dynalloc[i]
                };
            }
            for i in start..end {
                importance[i] = float::floorf(
                    0.5f32
                        + 13.0
                            * exp2(if follower[i] < 4.0f32 {
                                follower[i]
                            } else {
                                4.0f32
                            }),
                ) as i32;
            }
            if (!self.vbr || self.constrained_vbr) && !is_transient {
                for i in start..end {
                    follower[i] *= 0.5f32;
                }
            }
            for i in start..end {
                if i < 8 {
                    follower[i] *= 2_f32;
                }
                if i >= 12 {
                    follower[i] *= 0.5f32;
                }
            }
            // Compensate for Opus' under-allocation on tones.
            if tone.toneishness > 0.98 {
                // Upstream multiplies in float, and then divides by pi in double.
                let freq_bin =
                    float::floor(0.5 + f64::from(qext_scale as f32 * tone.freq * 120.0) / PI)
                        as i32;
                for i in start..end {
                    if freq_bin >= i32::from(ebands[i]) && freq_bin <= i32::from(ebands[i + 1]) {
                        follower[i] += 2.0;
                    }
                    if freq_bin >= i32::from(ebands[i]) - 1
                        && freq_bin <= i32::from(ebands[i + 1]) + 1
                    {
                        follower[i] += 1.0;
                    }
                    if freq_bin >= i32::from(ebands[i]) - 2
                        && freq_bin <= i32::from(ebands[i + 1]) + 2
                    {
                        follower[i] += 1.0;
                    }
                    if freq_bin >= i32::from(ebands[i]) - 3
                        && freq_bin <= i32::from(ebands[i + 1]) + 3
                    {
                        follower[i] += 0.5;
                    }
                }
                if freq_bin >= i32::from(ebands[end]) {
                    follower[end - 1] += 2.0;
                    follower[end - 2] += 1.0;
                }
            }
            if analysis.valid {
                for i in start..(if (19) < end { 19 } else { end }) {
                    follower[i] += 1.0f32 / 64.0f32 * i32::from(analysis.leak_boost[i]) as f32;
                }
            }
            // At a high bitrate, quantization noise can accumulate close to DC.
            if effective_bytes > 320 {
                follower[0] += (1e-3 * (effective_bytes - 320) as f32).min(1.5);
            }
            for i in start..end {
                let boost: i32;

                follower[i] = if follower[i] < 4_f32 {
                    follower[i]
                } else {
                    4_f32
                };
                let width = (channels as i32 * mode.band_width(i)) << lm;
                let boost_bits: i32 = if width < 6 {
                    boost = follower[i] as i32;
                    (boost * width) << BITRES
                } else if width > 48 {
                    boost = (follower[i] * 8_f32) as i32;
                    ((boost * width) << BITRES) / 8
                } else {
                    boost = (follower[i] * width as f32 / 6_f32) as i32;
                    (boost * 6) << BITRES
                };
                // The boosts get at most 2/3 of a CBR frame, or of a constrained VBR frame without
                // a transient.
                if (!self.vbr || self.constrained_vbr && !is_transient)
                    && (tot_boost + boost_bits) >> BITRES >> 3 > 2 * effective_bytes / 3
                {
                    let cap: i32 = (2 * effective_bytes / 3) << BITRES << 3;
                    offsets[i] = cap - tot_boost;
                    tot_boost = cap;
                    break;
                } else {
                    offsets[i] = boost;
                    tot_boost += boost_bits;
                }
            }
        } else {
            for i in start..end {
                importance[i] = 13;
            }
        }
        DynamicAllocation {
            max_depth,
            offsets,
            tot_boost,
            importance,
            spread_weight,
        }
    }

    /// Returns the target rate in 8th bits per frame.
    ///
    /// `surround_masking` is present if the encoder has a surround mask.
    // Upstream C: celt/celt_encoder.c:compute_vbr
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
        let nb_ebands = mode.nb_ebands;
        let coded_bands = if self.last_coded_bands != 0 {
            self.last_coded_bands
        } else {
            nb_ebands
        };
        coded_bins = i32::from(ebands[coded_bands]) << lm;
        if channels == 2 {
            coded_bins += i32::from(
                ebands[if intensity < coded_bands {
                    intensity
                } else {
                    coded_bands
                }],
            ) << lm;
        }
        target = base_target;
        if analysis.valid && f64::from(analysis.activity) < 0.4f64 {
            target -= ((coded_bins << BITRES) as f32 * (0.4f32 - analysis.activity)) as i32;
        }
        // Stereo savings.
        if channels == 2 {
            let coded_stereo_bands = if intensity < coded_bands {
                intensity
            } else {
                coded_bands
            };
            let coded_stereo_dof: i32 =
                (i32::from(ebands[coded_stereo_bands]) << lm) - coded_stereo_bands as i32;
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
        let bins: i32 = i32::from(ebands[nb_ebands - 2]) << lm;
        #[cfg(feature = "qext")]
        let bins: i32 = if self.enable_qext {
            (mode.short_mdct_size as i32) << lm
        } else {
            i32::from(ebands[nb_ebands - 2]) << lm
        };
        floor_depth = (((channels as i32 * bins) << 3) as f32 * max_depth) as i32;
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

/// Returns the bitrate of frames with `bits` bits.
// Upstream C: celt/celt.h:bits_to_bitrate
#[inline]
#[must_use]
pub(crate) fn bits_to_bitrate(bits: u32, fs: u32, frame_size: usize) -> u32 {
    // 6 times the frame rate is an integer for every frame size.
    bits * (6 * fs / frame_size as u32) / 6
}

/// Returns the bits of a frame at `bitrate`, rounded down.
// Upstream C: celt/celt.h:bitrate_to_bits
#[inline]
#[must_use]
pub(crate) fn bitrate_to_bits(bitrate: u32, fs: u32, frame_size: usize) -> u32 {
    bitrate * 6 / (6 * fs / frame_size as u32)
}
