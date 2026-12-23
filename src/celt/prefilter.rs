//! Pitch prefilter of the encoder.
//!
//! Upstream C: `celt/celt_encoder.c`

use std::f64::consts::PI;

use crate::{
    celt::{
        comb_filter::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, comb_filter},
        encoder::{Encoder, prefilter_stride},
        pitch::{pitch_downsample, pitch_search, remove_doubling},
        time_frequency::sum_magnitudes,
    },
    opus::analysis::AnalysisInfo,
};

impl Encoder {
    /// Searches the pitch of a frame and filters it in place.
    ///
    /// `scratch` holds the values `encoder::scratch_len` counts for the prefilter.
    ///
    /// Upstream C: celt/celt_encoder.c:run_prefilter
    #[allow(clippy::approx_constant, reason = "keeps the C literals")]
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    pub(crate) fn run_prefilter(
        &mut self,
        in_0: &mut [f32],
        coded_channels: i32,
        n_i32: i32,
        prefilter_tapset: i32,
        pitch: &mut i32,
        gain: &mut f32,
        qgain: &mut i32,
        enabled: i32,
        tf_estimate: f32,
        nb_available_bytes: i32,
        analysis: &AnalysisInfo,
        tone_freq: f32,
        toneishness: f32,
        scratch: &mut [f32],
    ) -> i32 {
        #[cfg(feature = "qext")]
        let qext_scale = self.qext_scale;
        #[cfg(not(feature = "qext"))]
        let qext_scale = 1;
        let mut pitch_index: i32;
        let mut gain1: f32;
        let mut pf_threshold: f32;
        let mut pf_on: i32;
        let mut qg: i32;
        let mode = self.mode;
        let overlap = mode.overlap as i32;
        let max_period = COMBFILTER_MAXPERIOD * qext_scale;
        let min_period = COMBFILTER_MINPERIOD * qext_scale;
        let pre_chan_len = (n_i32 + max_period) as usize;
        // The frame joins its history, so that each channel is contiguous before the filter.
        let stride = prefilter_stride(mode, max_period as usize);
        for (c, pre) in self
            .prefilter_mem
            .chunks_exact_mut(stride)
            .take(coded_channels as usize)
            .enumerate()
        {
            let in_src = c * (n_i32 + overlap) as usize + overlap as usize;
            pre[max_period as usize..pre_chan_len]
                .copy_from_slice(&in_0[in_src..in_src + n_i32 as usize]);
        }
        if enabled != 0 && toneishness > 0.99 {
            // If we detect that the signal is dominated by a single tone, don't rely
            // on the standard pitch estimator, as it can become unreliable.
            let mut multiple = 1i32;
            let mut tone_freq = tone_freq;
            // Using aliased version of the postfilter above 24 kHz.
            // Threshold is purposely slightly above pi to avoid triggering for fs=48kHz.
            if tone_freq * qext_scale as f32 >= 3.1416f32 {
                tone_freq = 3.141593f32 - tone_freq;
            }
            let tf = tone_freq * qext_scale as f32;
            // If the pitch is too high for our post-filter, apply pitch doubling
            // until we can get something that fits.
            while tf >= multiple as f32 * 0.39 {
                multiple += 1;
            }
            if tf > 0.006148 {
                pitch_index = ((0.5 + 2.0 * PI * f64::from(multiple) / f64::from(tf)) as i32)
                    .min(COMBFILTER_MAXPERIOD - 2);
            } else {
                // If the pitch is too low, using a very high pitch will actually give
                // us an improvement due to the DC component of the filter.
                pitch_index = COMBFILTER_MINPERIOD;
            }
            gain1 = 0.75;
        } else if enabled != 0 && self.complexity >= 5 {
            let pitch_buf_len = pre_chan_len >> 1;
            let (pitch_buf, pitch_scratch) = scratch.split_at_mut(pitch_buf_len);
            {
                let ch0 = &self.prefilter_mem[..pre_chan_len];
                if coded_channels == 2 {
                    let ch1 = &self.prefilter_mem[stride..stride + pre_chan_len];
                    pitch_downsample(&[ch0, ch1], pitch_buf, pitch_buf_len, 2, self.arch);
                } else {
                    pitch_downsample(&[ch0], pitch_buf, pitch_buf_len, 2, self.arch);
                }
            }
            // Don't search over the first/last ~1.5 octaves because short-term
            // correlation creates too many false positives there.
            pitch_index = pitch_search(
                &pitch_buf[(max_period >> 1) as usize..],
                pitch_buf,
                n_i32,
                max_period - 3 * min_period,
                pitch_scratch,
                self.arch,
            );
            pitch_index = max_period - pitch_index;
            gain1 = remove_doubling(
                pitch_buf,
                max_period,
                min_period,
                n_i32,
                &mut pitch_index,
                self.prefilter_period,
                self.prefilter_gain,
                pitch_scratch,
                self.arch,
            );
            if pitch_index > max_period - 2 * qext_scale {
                pitch_index = max_period - 2 * qext_scale;
            }
            pitch_index /= qext_scale;
            gain1 *= 0.7f32;
            if self.loss_rate > 2 {
                gain1 *= 0.5f32;
            }
            if self.loss_rate > 4 {
                gain1 *= 0.5f32;
            }
            if self.loss_rate > 8 {
                gain1 = 0 as f32;
            }
        } else {
            gain1 = 0 as f32;
            pitch_index = COMBFILTER_MINPERIOD;
        }
        if analysis.valid != 0 {
            gain1 *= analysis.max_pitch_ratio;
        }
        pf_threshold = 0.2f32;
        if (pitch_index - self.prefilter_period).abs() * 10 > pitch_index {
            pf_threshold += 0.2f32;
            // Completely disable the prefilter on strong transients without continuity.
            if tf_estimate > 0.98f32 {
                gain1 = 0.;
            }
        }
        if nb_available_bytes < 25 {
            pf_threshold += 0.1f32;
        }
        if nb_available_bytes < 35 {
            pf_threshold += 0.1f32;
        }
        if self.prefilter_gain > 0.4f32 {
            pf_threshold -= 0.1f32;
        }
        if self.prefilter_gain > 0.55f32 {
            pf_threshold -= 0.1f32;
        }
        pf_threshold = if pf_threshold > 0.2f32 {
            pf_threshold
        } else {
            0.2f32
        };
        if gain1 < pf_threshold {
            gain1 = 0 as f32;
            pf_on = 0;
            qg = 0;
        } else {
            // This block is intentionally not additionally gated by a total-bits
            // check because the `nb_available_bytes` thresholding above already
            // handles the low-bitrate edge.
            if ((gain1 - self.prefilter_gain).abs()) < 0.1f32 {
                gain1 = self.prefilter_gain;
            }
            qg = (0.5f32 + gain1 * 32_f32 / 3_f32).floor() as i32 - 1;
            qg = if 0 > (if (7) < qg { 7 } else { qg }) {
                0
            } else if (7) < qg {
                7
            } else {
                qg
            };
            gain1 = 0.09375f32 * (qg + 1) as f32;
            pf_on = 1;
        }
        let mut cancel_pitch = false;

        for c in 0..coded_channels as usize {
            let offset: i32 = mode.short_mdct_size - overlap;
            self.prefilter_period = self.prefilter_period.max(COMBFILTER_MINPERIOD);
            // Copy in_mem overlap into in_0
            let in_dst = c * (n_i32 + overlap) as usize;
            in_0[in_dst..in_dst + overlap as usize]
                .copy_from_slice(&self.in_mem[c * overlap as usize..(c + 1) * overlap as usize]);
            let in_base = in_dst + overlap as usize;
            let in_slice = &mut in_0[in_base..in_base + n_i32 as usize];
            {
                let pre_slice = &self.prefilter_mem[c * stride..][..pre_chan_len];
                if offset != 0 {
                    comb_filter(
                        in_slice,
                        0,
                        pre_slice,
                        max_period as usize,
                        self.prefilter_period,
                        self.prefilter_period,
                        offset,
                        -self.prefilter_gain,
                        -self.prefilter_gain,
                        self.prefilter_tapset,
                        self.prefilter_tapset,
                        &[],
                        0,
                        self.arch,
                    );
                }
                comb_filter(
                    in_slice,
                    offset as usize,
                    pre_slice,
                    (max_period + offset) as usize,
                    self.prefilter_period,
                    pitch_index,
                    n_i32 - offset,
                    -self.prefilter_gain,
                    -gain1,
                    self.prefilter_tapset,
                    prefilter_tapset,
                    mode.window,
                    overlap,
                    self.arch,
                );
            }
        }

        // Check if comb filter made things worse
        let unfiltered = &self.prefilter_mem[max_period as usize..];
        let filtered = &in_0[overlap as usize..];
        if coded_channels == 2 {
            let (unfiltered1, filtered1) = (
                &unfiltered[stride..],
                &filtered[(n_i32 + overlap) as usize..],
            );
            let [before0, before1, after0, after1] = sum_magnitudes(
                [unfiltered, unfiltered1, filtered, filtered1],
                n_i32 as usize,
            );
            let thresh0 = 0.25f32 * gain1 * before0 + 0.01f32 * before1;
            let thresh1 = 0.25f32 * gain1 * before1 + 0.01f32 * before0;
            // Don't use the filter if one channel gets significantly worse.
            if after0 - before0 > thresh0 || after1 - before1 > thresh1 {
                cancel_pitch = true;
            }
            // Use the filter only if at least one channel gets significantly better.
            if before0 - after0 < thresh0 && before1 - after1 < thresh1 {
                cancel_pitch = true;
            }
        } else {
            // Check that the mono channel actually got better.
            let [before, after] = sum_magnitudes([unfiltered, filtered], n_i32 as usize);
            if after > before {
                cancel_pitch = true;
            }
        }

        // If needed, revert to a gain of zero.
        if cancel_pitch {
            for c in 0..coded_channels as usize {
                let offset: i32 = mode.short_mdct_size - overlap;
                let pre_slice = &self.prefilter_mem[c * stride..][..pre_chan_len];
                let in_base = c * (n_i32 + overlap) as usize + overlap as usize;
                // Revert: copy original pre data back
                in_0[in_base..in_base + n_i32 as usize].copy_from_slice(
                    &pre_slice[max_period as usize..max_period as usize + n_i32 as usize],
                );
                // Re-apply transition with gain=0
                let in_slice = &mut in_0[in_base..in_base + n_i32 as usize];
                comb_filter(
                    in_slice,
                    offset as usize,
                    pre_slice,
                    (max_period + offset) as usize,
                    self.prefilter_period,
                    pitch_index,
                    overlap,
                    -self.prefilter_gain,
                    -0.,
                    self.prefilter_tapset,
                    prefilter_tapset,
                    mode.window,
                    overlap,
                    self.arch,
                );
            }
            gain1 = 0.;
            pf_on = 0;
            qg = 0;
        }

        for c in 0..coded_channels as usize {
            // Copy end of in_0 back into in_mem overlap
            let in_src = c * (n_i32 + overlap) as usize + n_i32 as usize;
            self.in_mem[c * overlap as usize..(c + 1) * overlap as usize]
                .copy_from_slice(&in_0[in_src..in_src + overlap as usize]);
            // Keep the last samples before the filter as the next frame's history.
            let pre = c * stride;
            self.prefilter_mem
                .copy_within(pre + n_i32 as usize..pre + pre_chan_len, pre);
        }
        *gain = gain1;
        *pitch = pitch_index;
        *qgain = qg;
        pf_on
    }
}
