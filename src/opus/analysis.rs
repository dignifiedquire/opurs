//! Tonality and music/speech detection analysis.
// Upstream C: `src/analysis.c`

mod mlp;
mod mlp_weights;
mod tables;

use alloc::{vec, vec::Vec};
use core::{cmp::Ordering, f64::consts::PI};
#[cfg(feature = "ent-dump")]
use std::eprintln;

use num_complex::Complex32;

use crate::{
    arch::{Arch, select_arch},
    celt::{
        encoder::{AnalysisInfo, LEAK_BANDS},
        float_cast::float2int,
        math::{fast_atan2f, log10, sqrt},
        mode::CustomMode,
    },
    float,
    opus::{
        activity::is_digital_silence,
        analysis::{
            mlp::run_mlp,
            tables::{ANALYSIS_WINDOW, DCT_TABLE, STD_FEATURE_BIAS, TBANDS},
        },
        downmix::{AnalysisInput, DOWNMIX_BUF_SIZE},
    },
};

/// The samples of a single analysis, 30 ms at 24 kHz.
// Upstream C: src/analysis.h:ANALYSIS_BUF_SIZE
pub(crate) const ANALYSIS_BUF_SIZE: usize = 720;

// Upstream C: src/analysis.h:DETECT_SIZE
const DETECT_SIZE: usize = 100;

// Upstream C: src/analysis.h:NB_FRAMES
const NB_FRAMES: usize = 8;

// Upstream C: src/analysis.h:NB_TBANDS
const NB_TBANDS: usize = 18;

#[allow(clippy::approx_constant, reason = "keeps the C literals")]
const LOG2_E_UPSTREAM: f32 = 1.442695f32;

// Upstream C: src/analysis.c:NB_TONAL_SKIP_BANDS
const NB_TONAL_SKIP_BANDS: usize = 9;

/// The distance of leakage below its source band, 15 dB as log2 of the amplitude.
// Upstream C: src/analysis.c:LEAKAGE_OFFSET
const LEAKAGE_OFFSET: f32 = 2.5f32;

/// The fall of leakage per 200 Hz, 12 dB as log2 of the amplitude.
// Upstream C: src/analysis.c:LEAKAGE_SLOPE
const LEAKAGE_SLOPE: f32 = 2.0f32;

// Upstream C: src/analysis.h:TonalityAnalysisState
#[derive(Clone, derive_more::Debug)]
#[repr(C)]
pub struct TonalityAnalysisState {
    pub arch: Arch,
    pub fs: u32,
    #[debug(skip)]
    pub angle: [f32; 240],
    #[debug(skip)]
    pub d_angle: [f32; 240],
    #[debug(skip)]
    pub d2_angle: [f32; 240],
    #[debug(skip)]
    pub inmem: [f32; 720],
    /// The number of usable samples in the buffer `inmem`.
    pub mem_fill: usize,
    #[debug(skip)]
    pub prev_band_tonality: [f32; 18],
    pub prev_tonality: f32,
    pub prev_bandwidth: usize,
    #[debug(skip)]
    pub e: [[f32; 18]; 8],
    #[debug(skip)]
    pub log_e: [[f32; 18]; 8],
    #[debug(skip)]
    pub low_e: [f32; 18],
    #[debug(skip)]
    pub high_e: [f32; 18],
    #[debug(skip)]
    pub mean_e: [f32; 19],
    #[debug(skip)]
    pub mem: [f32; 32],
    #[debug(skip)]
    pub cmean: [f32; 8],
    #[debug(skip)]
    pub std: [f32; 9],
    pub e_tracker: f32,
    pub low_e_count: f32,
    pub e_count: usize,
    pub count: usize,
    pub analysis_offset: usize,
    pub write_pos: usize,
    pub read_pos: usize,
    pub read_subframe: usize,
    pub hp_ener_accum: f32,
    pub initialized: bool,
    #[debug(skip)]
    pub rnn_state: [f32; 24],
    #[debug(skip)]
    pub downmix_state: [f32; 3],
    #[debug(skip)]
    pub info: [AnalysisInfo; 100],
    /// Scratch for the downmixed input of one call, before it is resampled.
    #[debug(skip)]
    pub downmix_buf: Vec<f32>,
}

impl Default for TonalityAnalysisState {
    fn default() -> Self {
        Self {
            arch: Arch::default(),
            fs: 0,
            angle: [0.0; 240],
            d_angle: [0.0; 240],
            d2_angle: [0.0; 240],
            inmem: [0.0; 720],
            mem_fill: 0,
            prev_band_tonality: [0.0; 18],
            prev_tonality: 0.0,
            prev_bandwidth: 0,
            e: [[0.0; 18]; 8],
            log_e: [[0.0; 18]; 8],
            low_e: [0.0; 18],
            high_e: [0.0; 18],
            mean_e: [0.0; 19],
            mem: [0.0; 32],
            cmean: [0.0; 8],
            std: [0.0; 9],
            e_tracker: 0.0,
            low_e_count: 0.0,
            e_count: 0,
            count: 0,
            analysis_offset: 0,
            write_pos: 0,
            read_pos: 0,
            read_subframe: 0,
            hp_ener_accum: 0.0,
            initialized: false,
            rnn_state: [0.0; 24],
            downmix_state: [0.0; 3],
            info: [AnalysisInfo::default(); 100],
            downmix_buf: vec![0.0; DOWNMIX_BUF_SIZE],
        }
    }
}

/// Returns the position before `pos` in the ring of [`TonalityAnalysisState::info`].
fn position_before(pos: usize) -> usize {
    pos.checked_sub(1).unwrap_or(DETECT_SIZE - 1)
}

impl TonalityAnalysisState {
    // Upstream C: src/analysis.c:tonality_analysis_init
    pub fn init(&mut self, fs: u32) {
        self.arch = select_arch();
        self.fs = fs;
        self.reset();
    }

    /// Resets a `TonalityAnalysisState` struct.
    ///
    /// Call this when there's a discontinuity in the data. It keeps `arch` and `fs`.
    // Upstream C: src/analysis.c:tonality_analysis_reset
    pub fn reset(&mut self) {
        self.angle = [0.0; 240];
        self.d_angle = [0.0; 240];
        self.d2_angle = [0.0; 240];
        self.inmem = [0.0; 720];
        self.mem_fill = 0;
        self.prev_band_tonality = [0.0; 18];
        self.prev_tonality = 0.0;
        self.prev_bandwidth = 0;
        self.e = [[0.0; 18]; 8];
        self.log_e = [[0.0; 18]; 8];
        self.low_e = [0.0; 18];
        self.high_e = [0.0; 18];
        self.mean_e = [0.0; 19];
        self.mem = [0.0; 32];
        self.cmean = [0.0; 8];
        self.std = [0.0; 9];
        self.e_tracker = 0.0;
        self.low_e_count = 0.0;
        self.e_count = 0;
        self.count = 0;
        self.analysis_offset = 0;
        self.write_pos = 0;
        self.read_pos = 0;
        self.read_subframe = 0;
        self.hp_ener_accum = 0.0;
        self.initialized = false;
        self.rnn_state = [0.0; 24];
        self.downmix_state = [0.0; 3];
        self.info = [AnalysisInfo::default(); 100];
    }

    // Upstream C: src/analysis.c:tonality_get_info
    pub(crate) fn get_info(&mut self, len: usize) -> AnalysisInfo {
        let mut tonality_max: f32;
        let mut tonality_avg: f32;
        let mut tonality_count: usize;
        let mut i: usize;

        let mut prob_avg: f32;
        let mut prob_count: f32;
        let mut prob_min: f32;
        let mut prob_max: f32;

        let mut mpos: usize;
        let mut vpos: usize;
        let mut bandwidth_span: usize;
        let fs = self.fs as usize;
        let mut pos = self.read_pos;
        let curr_lookahead = (self.write_pos + DETECT_SIZE - self.read_pos) % DETECT_SIZE;
        self.read_subframe += len / (fs / 400);
        while self.read_subframe >= 8 {
            self.read_subframe -= 8;
            self.read_pos += 1;
        }
        if self.read_pos >= DETECT_SIZE {
            self.read_pos -= DETECT_SIZE;
        }
        if len > fs / 50 && pos != self.write_pos {
            pos += 1;
            if pos == DETECT_SIZE {
                pos = 0;
            }
        }
        if pos == self.write_pos {
            pos = position_before(pos);
        }
        let pos0 = pos;
        let mut info_out = self.info[pos];
        if !info_out.valid {
            return info_out;
        }
        tonality_avg = info_out.tonality;
        tonality_max = tonality_avg;
        tonality_count = 1;
        bandwidth_span = 6;
        // The tone detector lags, so the next positions count too.
        i = 0;
        while i < 3 {
            pos += 1;
            if pos == DETECT_SIZE {
                pos = 0;
            }
            if pos == self.write_pos {
                break;
            }
            tonality_max = if tonality_max > self.info[pos].tonality {
                tonality_max
            } else {
                self.info[pos].tonality
            };
            tonality_avg += self.info[pos].tonality;
            tonality_count += 1;
            info_out.bandwidth = info_out.bandwidth.max(self.info[pos].bandwidth);
            bandwidth_span -= 1;
            i += 1;
        }
        pos = pos0;
        i = 0;
        while i < bandwidth_span {
            pos = position_before(pos);
            if pos == self.write_pos {
                break;
            }
            info_out.bandwidth = info_out.bandwidth.max(self.info[pos].bandwidth);
            i += 1;
        }
        info_out.tonality = if tonality_avg / tonality_count as f32 > tonality_max - 0.2f32 {
            tonality_avg / tonality_count as f32
        } else {
            tonality_max - 0.2f32
        };
        vpos = pos0;
        mpos = vpos;
        // With enough look-ahead, this compensates the delay of the two probabilities, about 5
        // positions for music and 1 for activity.
        if curr_lookahead > 15 {
            mpos += 5;
            if mpos >= DETECT_SIZE {
                mpos -= DETECT_SIZE;
            }
            vpos += 1;
            if vpos >= DETECT_SIZE {
                vpos -= DETECT_SIZE;
            }
        }
        // A switch from speech to music at position `k` costs 10 times the activity at `k`, plus
        // the sum of `activity * (music_prob - threshold)` over the positions before `k`. Each `k`
        // gives the threshold at which a switch now costs the same as one at `k`. `prob_min` is the
        // lowest of them, so a switch now is the best choice for every threshold below it.
        // `prob_max` is the counterpart for a switch from music to speech.
        prob_min = 1.0f32;
        prob_max = 0.0f32;
        let vad_prob: f32 = self.info[vpos].activity_probability;
        prob_count = if 0.1f32 > vad_prob { 0.1f32 } else { vad_prob };
        prob_avg = (if 0.1f32 > vad_prob { 0.1f32 } else { vad_prob }) * self.info[mpos].music_prob;
        loop {
            mpos += 1;
            if mpos == DETECT_SIZE {
                mpos = 0;
            }
            if mpos == self.write_pos {
                break;
            }
            vpos += 1;
            if vpos == DETECT_SIZE {
                vpos = 0;
            }
            if vpos == self.write_pos {
                break;
            }
            let pos_vad = self.info[vpos].activity_probability;
            prob_min = if (prob_avg - 10_f32 * (vad_prob - pos_vad)) / prob_count < prob_min {
                (prob_avg - 10_f32 * (vad_prob - pos_vad)) / prob_count
            } else {
                prob_min
            };
            prob_max = if (prob_avg + 10_f32 * (vad_prob - pos_vad)) / prob_count > prob_max {
                (prob_avg + 10_f32 * (vad_prob - pos_vad)) / prob_count
            } else {
                prob_max
            };
            prob_count += if 0.1f32 > pos_vad { 0.1f32 } else { pos_vad };
            prob_avg +=
                (if 0.1f32 > pos_vad { 0.1f32 } else { pos_vad }) * self.info[mpos].music_prob;
        }
        info_out.music_prob = prob_avg / prob_count;
        // With a threshold above the average, no switch to music is worth its cost, so the average
        // caps `prob_min`. It limits `prob_max` from below for the same reason.
        prob_min = if prob_avg / prob_count < prob_min {
            prob_avg / prob_count
        } else {
            prob_min
        };
        prob_max = if prob_avg / prob_count > prob_max {
            prob_avg / prob_count
        } else {
            prob_max
        };
        prob_min = if prob_min > 0.0f32 { prob_min } else { 0.0f32 };
        prob_max = if prob_max < 1.0f32 { prob_max } else { 1.0f32 };
        if curr_lookahead < 10 {
            let mut pmin: f32 = prob_min;
            let mut pmax: f32 = prob_max;
            pos = pos0;
            i = 0;
            while i < self.count.saturating_sub(1).min(15) {
                pos = position_before(pos);
                pmin = if pmin < self.info[pos].music_prob {
                    pmin
                } else {
                    self.info[pos].music_prob
                };
                pmax = if pmax > self.info[pos].music_prob {
                    pmax
                } else {
                    self.info[pos].music_prob
                };
                i += 1;
            }
            // Moves the limits apart, so that a switch is less likely during active audio.
            pmin = if 0.0f32 > pmin - 0.1f32 * vad_prob {
                0.0f32
            } else {
                pmin - 0.1f32 * vad_prob
            };
            pmax = if 1.0f32 < pmax + 0.1f32 * vad_prob {
                1.0f32
            } else {
                pmax + 0.1f32 * vad_prob
            };
            prob_min += (1.0f32 - 0.1f32 * curr_lookahead as f32) * (pmin - prob_min);
            prob_max += (1.0f32 - 0.1f32 * curr_lookahead as f32) * (pmax - prob_max);
        }
        info_out.music_prob_min = prob_min;
        info_out.music_prob_max = prob_max;
        info_out
    }

    // Upstream C: src/analysis.c:tonality_analysis
    #[inline(never)] // Inlined, its loops can run out of registers for their constants.
    fn analyze(
        &mut self,
        celt_mode: &CustomMode,
        input: &AnalysisInput<'_>,
        mut len: usize,
        mut offset: usize,
        lsb_depth: u8,
    ) {
        let mut i: usize;
        let mut b: usize;
        let n: usize = 480;
        let n2: usize = 240;
        let mut band_tonality: [f32; 18] = [0.; 18];
        let mut log_e: [f32; 18] = [0.; 18];
        let mut bfcc: [f32; 8] = [0.; 8];
        let mut features: [f32; 25] = [0.; 25];
        let mut frame_tonality: f32;
        let mut max_frame_tonality: f32;
        let mut frame_noisiness: f32;
        let pi4: f32 = (PI * PI * PI * PI) as f32;
        let mut slope: f32 = 0 as f32;
        let mut frame_stationarity: f32;
        let mut relative_e: f32;

        let mut alpha_e2: f32;
        let mut frame_loudness: f32;
        let mut bandwidth_mask: f32;
        let mut is_masked = [false; 19];
        let mut bandwidth: usize;
        let mut max_e: f32;
        let mut noise_floor: f32;

        let mut tonality2: [f32; 240] = [0.; 240];
        let mut mid_e: [f32; 8] = [0.; 8];
        let mut spec_variability: f32 = 0 as f32;
        let mut band_log2: [f32; 19] = [0.; 19];
        let mut leakage_from: [f32; 19] = [0.; 19];
        let mut leakage_to: [f32; 19] = [0.; 19];
        let mut below_max_pitch: f32;
        let mut above_max_pitch: f32;

        if !self.initialized {
            self.mem_fill = 240;
            self.initialized = true;
        }
        let alpha: f32 = 1.0f32 / (1 + self.count).min(10) as f32;
        let alpha_e: f32 = 1.0f32 / (1 + self.count).min(25) as f32;
        // From the 100th window on, the energies in `mean_e` fall by at most 2.2 dB per second.
        alpha_e2 = 1.0f32 / (1 + self.count).min(100) as f32;
        if self.count <= 1 {
            alpha_e2 = 1_f32;
        }
        if self.fs == 48000 {
            len /= 2;
            offset /= 2;
        } else if self.fs == 16000 {
            len = 3 * len / 2;
            offset = 3 * offset / 2;
        }
        // `len` and `offset` count samples at 24 kHz from here on.
        let kfft = celt_mode.mdct.kfft[0];
        let sub = len.min(ANALYSIS_BUF_SIZE - self.mem_fill);
        self.hp_ener_accum += input.downmix_and_resample(
            &mut self.inmem[self.mem_fill..self.mem_fill + sub],
            &mut self.downmix_state,
            &mut self.downmix_buf,
            offset,
            self.fs,
        );
        if self.mem_fill + len < ANALYSIS_BUF_SIZE {
            self.mem_fill += len;
            return;
        }
        let hp_ener: f32 = self.hp_ener_accum;
        let info_idx: usize = self.write_pos;
        self.write_pos += 1;
        if self.write_pos >= DETECT_SIZE {
            self.write_pos -= DETECT_SIZE;
        }
        let is_silence = is_digital_silence(&self.inmem, lsb_depth);
        let mut in_0: [Complex32; 480] = [Complex32::ZERO; 480];
        let mut out: [Complex32; 480] = [Complex32::ZERO; 480];
        let mut tonality: [f32; 240] = [0.; 240];
        let mut noisiness: [f32; 240] = [0.; 240];
        i = 0;
        while i < n2 {
            let w: f32 = ANALYSIS_WINDOW[i];
            in_0[i].re = w * self.inmem[i];
            in_0[i].im = w * self.inmem[n2 + i];
            in_0[n - i - 1].re = w * self.inmem[n - i - 1];
            in_0[n - i - 1].im = w * self.inmem[n + n2 - i - 1];
            i += 1;
        }
        // The last 10 ms start the next window.
        self.inmem.copy_within(480..720, 0);
        let remaining = self.mem_fill + len - ANALYSIS_BUF_SIZE;
        self.hp_ener_accum = input.downmix_and_resample(
            &mut self.inmem[240..240 + remaining],
            &mut self.downmix_state,
            &mut self.downmix_buf,
            offset + ANALYSIS_BUF_SIZE - self.mem_fill,
            self.fs,
        );
        self.mem_fill = 240 + remaining;
        if is_silence {
            let prev_pos = position_before(position_before(self.write_pos));
            self.info[info_idx] = self.info[prev_pos];
            return;
        }
        kfft.transform(&in_0, &mut out);
        // A NaN in the input reaches every output, so a single check is enough.
        if out[0].re.is_nan() {
            self.info[info_idx].valid = false;
            return;
        }
        i = 1;
        while i < n2 {
            let mut mod1: f32;
            let mut mod2: f32;
            let x1r: f32 = out[i].re + out[n - i].re;
            let x1i: f32 = out[i].im - out[n - i].im;
            let x2r: f32 = out[i].im + out[n - i].im;
            let x2i: f32 = out[n - i].re - out[i].re;
            let angle: f32 = (f64::from(0.5f32) / PI) as f32 * fast_atan2f(x1i, x1r);
            let d_angle: f32 = angle - self.angle[i];
            let d2_angle: f32 = d_angle - self.d_angle[i];
            let angle2: f32 = (f64::from(0.5f32) / PI) as f32 * fast_atan2f(x2i, x2r);
            let d_angle2: f32 = angle2 - angle;
            let d2_angle2: f32 = d_angle2 - d_angle;
            mod1 = d2_angle - float2int(d2_angle) as f32;
            noisiness[i] = (mod1).abs();
            mod1 *= mod1;
            mod1 *= mod1;
            mod2 = d2_angle2 - float2int(d2_angle2) as f32;
            noisiness[i] += (mod2).abs();
            mod2 *= mod2;
            mod2 *= mod2;
            let avg_mod: f32 = 0.25f32 * (self.d2_angle[i] + mod1 + 2_f32 * mod2);
            // `tonality` lags behind `tonality2`, but is more reliable.
            tonality[i] = 1.0f32 / (1.0f32 + 40.0f32 * 16.0f32 * pi4 * avg_mod) - 0.015f32;
            tonality2[i] = 1.0f32 / (1.0f32 + 40.0f32 * 16.0f32 * pi4 * mod2) - 0.015f32;
            self.angle[i] = angle2;
            self.d_angle[i] = d_angle2;
            self.d2_angle[i] = mod2;
            i += 1;
        }
        i = 2;
        while i < n2 - 1 {
            let tt: f32 = if tonality2[i]
                < (if tonality2[i - 1] > tonality2[i + 1] {
                    tonality2[i - 1]
                } else {
                    tonality2[i + 1]
                }) {
                tonality2[i]
            } else if tonality2[i - 1] > tonality2[i + 1] {
                tonality2[i - 1]
            } else {
                tonality2[i + 1]
            };
            tonality[i] = 0.9f32
                * (if tonality[i] > tt - 0.1f32 {
                    tonality[i]
                } else {
                    tt - 0.1f32
                });
            i += 1;
        }
        frame_tonality = 0 as f32;
        max_frame_tonality = 0 as f32;
        self.info[info_idx].activity = 0 as f32;
        frame_noisiness = 0 as f32;
        frame_stationarity = 0 as f32;
        if self.count == 0 {
            b = 0;
            while b < NB_TBANDS {
                self.low_e[b] = 1e10f64 as f32;
                self.high_e[b] = -1e10f64 as f32;
                b += 1;
            }
        }
        relative_e = 0 as f32;
        frame_loudness = 0 as f32;
        let mut e: f32;

        // The bins below `TBANDS[0]` are a band of their own, and DC needs another formula.
        let x1r_0: f32 = 2_f32 * out[0_usize].re;
        let x2r_0: f32 = 2_f32 * out[0_usize].im;
        e = x1r_0 * x1r_0 + x2r_0 * x2r_0;
        i = 1;
        while i < 4 {
            let bin_e: f32 = out[i].re * out[i].re
                + out[n - i].re * out[n - i].re
                + out[i].im * out[i].im
                + out[n - i].im * out[n - i].im;
            e += bin_e;
            i += 1;
        }
        e *= 1.0f32 / 32768.0 / 32768.0;
        let mut loge0: f32 = float::log(f64::from(e + 1e-10f32)) as f32;
        band_log2[0_usize] = 0.5f32 * LOG2_E_UPSTREAM * loge0;
        b = 0;
        while b < NB_TBANDS {
            let mut e_0: f32 = 0 as f32;
            let mut t_e: f32 = 0 as f32;
            let mut n_e: f32 = 0 as f32;
            let mut l1: f32;
            let mut l2: f32;
            let mut stationarity: f32;
            i = TBANDS[b];
            while i < TBANDS[b + 1] {
                let bin_e_0: f32 = out[i].re * out[i].re
                    + out[n - i].re * out[n - i].re
                    + out[i].im * out[i].im
                    + out[n - i].im * out[n - i].im;
                let bin_e_0 = bin_e_0 * (1.0f32 / 32768.0 / 32768.0);
                e_0 += bin_e_0;
                t_e += bin_e_0
                    * (if 0 as f32 > tonality[i] {
                        0 as f32
                    } else {
                        tonality[i]
                    });
                n_e += bin_e_0 * 2.0f32 * (0.5f32 - noisiness[i]);
                i += 1;
            }
            // A higher energy could cause NaN later. The comparison also fails for NaN itself.
            if e_0.partial_cmp(&1e9f32) != Some(Ordering::Less) {
                self.info[info_idx].valid = false;
                return;
            }
            self.e[self.e_count][b] = e_0;
            frame_noisiness += n_e / (1e-15f32 + e_0);
            frame_loudness += sqrt(e_0 + 1e-10f32);
            loge0 = float::log(f64::from(e_0 + 1e-10f32)) as f32;
            log_e[b] = loge0;
            band_log2[b + 1] = 0.5f32 * LOG2_E_UPSTREAM * loge0;
            self.log_e[self.e_count][b] = log_e[b];
            if self.count == 0 {
                self.low_e[b] = log_e[b];
                self.high_e[b] = self.low_e[b];
            }
            if f64::from(self.high_e[b]) > f64::from(self.low_e[b]) + 7.5f64 {
                if self.high_e[b] - log_e[b] > log_e[b] - self.low_e[b] {
                    self.high_e[b] -= 0.01f32;
                } else {
                    self.low_e[b] += 0.01f32;
                }
            }
            if log_e[b] > self.high_e[b] {
                self.high_e[b] = log_e[b];
                self.low_e[b] = if self.high_e[b] - 15_f32 > self.low_e[b] {
                    self.high_e[b] - 15_f32
                } else {
                    self.low_e[b]
                };
            } else if log_e[b] < self.low_e[b] {
                self.low_e[b] = log_e[b];
                self.high_e[b] = if (self.low_e[b] + 15_f32) < self.high_e[b] {
                    self.low_e[b] + 15_f32
                } else {
                    self.high_e[b]
                };
            }
            relative_e += (log_e[b] - self.low_e[b]) / (1e-5f32 + (self.high_e[b] - self.low_e[b]));
            l2 = 0 as f32;
            l1 = l2;
            i = 0;
            while i < NB_FRAMES {
                l1 += sqrt(self.e[i][b]);
                l2 += self.e[i][b];
                i += 1;
            }
            // Upstream adds `1e-15` as a double, so the root is a double as well.
            stationarity =
                0.99f32.min(l1 / float::sqrt(1e-15 + f64::from(NB_FRAMES as f32 * l2)) as f32);
            stationarity *= stationarity;
            stationarity *= stationarity;
            frame_stationarity += stationarity;
            band_tonality[b] = if t_e / (1e-15f32 + e_0) > stationarity * self.prev_band_tonality[b]
            {
                t_e / (1e-15f32 + e_0)
            } else {
                stationarity * self.prev_band_tonality[b]
            };
            frame_tonality += band_tonality[b];
            if b >= NB_TBANDS - NB_TONAL_SKIP_BANDS {
                frame_tonality -= band_tonality[b + NB_TONAL_SKIP_BANDS - NB_TBANDS];
            }
            max_frame_tonality =
                if max_frame_tonality > (1.0f32 + 0.03f32 * (b as f32 - 18.0)) * frame_tonality {
                    max_frame_tonality
                } else {
                    (1.0f32 + 0.03f32 * (b as f32 - 18.0)) * frame_tonality
                };
            slope += band_tonality[b] * (b as f32 - 8.0);
            self.prev_band_tonality[b] = band_tonality[b];
            b += 1;
        }
        leakage_from[0_usize] = band_log2[0_usize];
        leakage_to[0_usize] = band_log2[0_usize] - LEAKAGE_OFFSET;
        b = 1;
        while b < NB_TBANDS + 1 {
            let leak_slope: f32 = LEAKAGE_SLOPE * (TBANDS[b] - TBANDS[b - 1]) as f32 / 4_f32;
            leakage_from[b] = if leakage_from[b - 1] + leak_slope < band_log2[b] {
                leakage_from[b - 1] + leak_slope
            } else {
                band_log2[b]
            };
            leakage_to[b] = if leakage_to[b - 1] - leak_slope > band_log2[b] - 2.5f32 {
                leakage_to[b - 1] - leak_slope
            } else {
                band_log2[b] - 2.5f32
            };
            b += 1;
        }
        for b in (0..NB_TBANDS - 1).rev() {
            let leak_slope_0: f32 = LEAKAGE_SLOPE * (TBANDS[b + 1] - TBANDS[b]) as f32 / 4_f32;
            leakage_from[b] = if leakage_from[b + 1] + leak_slope_0 < leakage_from[b] {
                leakage_from[b + 1] + leak_slope_0
            } else {
                leakage_from[b]
            };
            leakage_to[b] = if leakage_to[b + 1] - leak_slope_0 > leakage_to[b] {
                leakage_to[b + 1] - leak_slope_0
            } else {
                leakage_to[b]
            };
        }
        // The first term is the boost a weak band needs against the analysis leakage of louder
        // neighbors. The second one is for a loud band, because its quantization noise leaks into
        // weaker neighbors in the synthesis.
        b = 0;
        while b < NB_TBANDS + 1 {
            let boost: f32 = (if 0 as f32 > leakage_to[b] - band_log2[b] {
                0 as f32
            } else {
                leakage_to[b] - band_log2[b]
            }) + (if 0 as f32 > band_log2[b] - (leakage_from[b] + 2.5f32) {
                0 as f32
            } else {
                band_log2[b] - (leakage_from[b] + 2.5f32)
            });
            self.info[info_idx].leak_boost[b] =
                u8::try_from(float::floor(0.5f64 + f64::from(64.0f32 * boost)) as i32)
                    .unwrap_or(u8::MAX);
            b += 1;
        }
        while b < LEAK_BANDS {
            self.info[info_idx].leak_boost[b] = 0;
            b += 1;
        }
        i = 0;
        while i < NB_FRAMES {
            let mut j: usize;
            let mut mindist: f32 = 1e15f32;
            j = 0;
            while j < NB_FRAMES {
                let mut k: usize;
                let mut dist: f32 = 0 as f32;
                k = 0;
                while k < NB_TBANDS {
                    let tmp: f32 = self.log_e[i][k] - self.log_e[j][k];
                    dist += tmp * tmp;
                    k += 1;
                }
                if j != i {
                    mindist = if mindist < dist { mindist } else { dist };
                }
                j += 1;
            }
            spec_variability += mindist;
            i += 1;
        }
        spec_variability = sqrt(spec_variability / NB_FRAMES as f32 / NB_TBANDS as f32);
        bandwidth_mask = 0 as f32;
        bandwidth = 0;
        max_e = 0 as f32;
        noise_floor = 5.7e-4f32 / (1_i32 << lsb_depth.saturating_sub(8)) as f32;
        noise_floor *= noise_floor;
        below_max_pitch = 0 as f32;
        above_max_pitch = 0 as f32;
        b = 0;
        while b < NB_TBANDS {
            let mut e_1: f32 = 0 as f32;

            let band_start: usize = TBANDS[b];
            let band_end: usize = TBANDS[b + 1];
            i = band_start;
            while i < band_end {
                let bin_e_1: f32 = out[i].re * out[i].re
                    + out[n - i].re * out[n - i].re
                    + out[i].im * out[i].im
                    + out[n - i].im * out[n - i].im;
                e_1 += bin_e_1;
                i += 1;
            }
            e_1 *= 1.0f32 / 32768.0 / 32768.0;
            max_e = if max_e > e_1 { max_e } else { e_1 };
            if band_start < 64 {
                below_max_pitch += e_1;
            } else {
                above_max_pitch += e_1;
            }
            self.mean_e[b] = if (1_f32 - alpha_e2) * self.mean_e[b] > e_1 {
                (1_f32 - alpha_e2) * self.mean_e[b]
            } else {
                e_1
            };
            let em: f32 = if e_1 > self.mean_e[b] {
                e_1
            } else {
                self.mean_e[b]
            };
            // A band is active if it is less than 90 dB below the loudest band so far, the most
            // that masking can hide, and above the noise of the PCM quantization. `TBANDS` leaves
            // out the first CELT band, so band `b` is band `b + 1` of CELT.
            if e_1 * 1e9f32 > max_e
                && (em > 3_f32 * noise_floor * (band_end - band_start) as f32
                    || e_1 > noise_floor * (band_end - band_start) as f32)
            {
                bandwidth = b + 1;
            }
            is_masked[b] = e_1
                < (if self.prev_bandwidth > b {
                    0.01f32
                } else {
                    0.05f32
                }) * bandwidth_mask;
            // The mask falls by 13 dB per band.
            bandwidth_mask = if 0.05f32 * bandwidth_mask > e_1 {
                0.05f32 * bandwidth_mask
            } else {
                e_1
            };
            b += 1;
        }
        if self.fs == 48000 {
            let e_2: f32 = hp_ener * (1.0f32 / (60 * 60) as f32);
            // The last two bands have no spectrum here, only the energy above 12 kHz. Its high-pass
            // leaks low frequencies, so the threshold is higher than for the other bands.
            let noise_ratio: f32 = if self.prev_bandwidth == 20 {
                10.0f32
            } else {
                30.0f32
            };
            above_max_pitch += e_2;
            self.mean_e[b] = if (1_f32 - alpha_e2) * self.mean_e[b] > e_2 {
                (1_f32 - alpha_e2) * self.mean_e[b]
            } else {
                e_2
            };
            let em_0: f32 = if e_2 > self.mean_e[b] {
                e_2
            } else {
                self.mean_e[b]
            };
            if em_0 > 3_f32 * noise_ratio * noise_floor * 160_f32
                || e_2 > noise_ratio * noise_floor * 160_f32
            {
                bandwidth = 20;
            }
            is_masked[b] = e_2
                < (if self.prev_bandwidth == 20 {
                    0.01f32
                } else {
                    0.05f32
                }) * bandwidth_mask;
        }
        if above_max_pitch > below_max_pitch {
            self.info[info_idx].max_pitch_ratio = below_max_pitch / above_max_pitch;
        } else {
            self.info[info_idx].max_pitch_ratio = 1_f32;
        }
        // The resampler can alias a little energy into the first band past the bandwidth of the
        // input, so a masked last band does not count.
        if bandwidth == 20 && is_masked[NB_TBANDS] {
            bandwidth -= 2;
        } else if bandwidth > 0 && bandwidth <= NB_TBANDS && is_masked[bandwidth - 1] {
            bandwidth -= 1;
        }
        if self.count <= 2 {
            bandwidth = 20;
        }
        frame_loudness = 20f32 * log10(frame_loudness);
        self.e_tracker = if self.e_tracker - 0.003f32 > frame_loudness {
            self.e_tracker - 0.003f32
        } else {
            frame_loudness
        };
        self.low_e_count *= 1_f32 - alpha_e;
        if frame_loudness < self.e_tracker - 30_f32 {
            self.low_e_count += alpha_e;
        }
        i = 0;
        while i < 8 {
            let mut sum: f32 = 0 as f32;
            b = 0;
            while b < 16 {
                sum += DCT_TABLE[i * 16 + b] * log_e[b];
                b += 1;
            }
            bfcc[i] = sum;
            i += 1;
        }
        i = 0;
        while i < 8 {
            let mut sum_0: f32 = 0 as f32;
            b = 0;
            while b < 16 {
                sum_0 += DCT_TABLE[i * 16 + b] * 0.5f32 * (self.high_e[b] + self.low_e[b]);
                b += 1;
            }
            mid_e[i] = sum_0;
            i += 1;
        }
        frame_stationarity /= NB_TBANDS as f32;
        relative_e /= NB_TBANDS as f32;
        if self.count < 10 {
            relative_e = 0.5f32;
        }
        frame_noisiness /= NB_TBANDS as f32;
        self.info[info_idx].activity = frame_noisiness + (1_f32 - frame_noisiness) * relative_e;
        frame_tonality = max_frame_tonality / (NB_TBANDS - NB_TONAL_SKIP_BANDS) as f32;
        frame_tonality = if frame_tonality > self.prev_tonality * 0.8f32 {
            frame_tonality
        } else {
            self.prev_tonality * 0.8f32
        };
        self.prev_tonality = frame_tonality;
        slope /= (8 * 8) as f32;
        self.info[info_idx].tonality_slope = slope;
        self.e_count = (self.e_count + 1) % NB_FRAMES;
        self.count = (self.count + 1).min(10000);
        self.info[info_idx].tonality = frame_tonality;
        i = 0;
        while i < 4 {
            features[i] = -0.12299f32 * (bfcc[i] + self.mem[i + 24])
                + 0.49195f32 * (self.mem[i] + self.mem[i + 16])
                + 0.69693f32 * self.mem[i + 8]
                - 1.4349f32 * self.cmean[i];
            i += 1;
        }
        i = 0;
        while i < 4 {
            self.cmean[i] = (1_f32 - alpha) * self.cmean[i] + alpha * bfcc[i];
            i += 1;
        }
        i = 0;
        while i < 4 {
            features[4 + i] = 0.63246f32 * (bfcc[i] - self.mem[i + 24])
                + 0.31623f32 * (self.mem[i] - self.mem[i + 16]);
            i += 1;
        }
        i = 0;
        while i < 3 {
            features[8 + i] = 0.53452f32 * (bfcc[i] + self.mem[i + 24])
                - 0.26726f32 * (self.mem[i] + self.mem[i + 16])
                - 0.53452f32 * self.mem[i + 8];
            i += 1;
        }
        if self.count > 5 {
            i = 0;
            while i < 9 {
                self.std[i] = (1_f32 - alpha) * self.std[i] + alpha * features[i] * features[i];
                i += 1;
            }
        }
        i = 0;
        while i < 4 {
            features[i] = bfcc[i] - mid_e[i];
            i += 1;
        }
        i = 0;
        while i < 8 {
            self.mem[i + 24] = self.mem[i + 16];
            self.mem[i + 16] = self.mem[i + 8];
            self.mem[i + 8] = self.mem[i];
            self.mem[i] = bfcc[i];
            i += 1;
        }
        i = 0;
        while i < 9 {
            features[11 + i] = sqrt(self.std[i]) - STD_FEATURE_BIAS[i];
            i += 1;
        }
        features[18] = spec_variability - 0.78f32;
        features[20] = self.info[info_idx].tonality - 0.154723f32;
        features[21] = self.info[info_idx].activity - 0.724643f32;
        features[22] = frame_stationarity - 0.743717f32;
        features[23] = self.info[info_idx].tonality_slope + 0.069216f32;
        features[24] = self.low_e_count - 0.067930f32;

        let frame_probs = run_mlp(&features, &mut self.rnn_state);

        self.info[info_idx].activity_probability = frame_probs[1];
        self.info[info_idx].music_prob = frame_probs[0];
        self.info[info_idx].bandwidth = bandwidth;
        self.prev_bandwidth = bandwidth;
        self.info[info_idx].noisiness = frame_noisiness;
        self.info[info_idx].valid = true;

        #[cfg(feature = "ent-dump")]
        eprintln!(
            "tonality_analysis: \
    tonality=0x{:x} tonality_slope=0x{:x} noisiness=0x{:x} activity=0x{:x} music_prob=0x{:x} \
    music_prob_min=0x{:x} music_prob_max=0x{:x} activity_probability=0x{:x} max_pitch_ratio=0x{:x}",
            self.info[info_idx].tonality.to_bits(),
            self.info[info_idx].tonality_slope.to_bits(),
            self.info[info_idx].noisiness.to_bits(),
            self.info[info_idx].activity.to_bits(),
            self.info[info_idx].music_prob.to_bits(),
            self.info[info_idx].music_prob_min.to_bits(),
            self.info[info_idx].music_prob_max.to_bits(),
            self.info[info_idx].activity_probability.to_bits(),
            self.info[info_idx].max_pitch_ratio.to_bits()
        );
    }

    // Upstream C: src/analysis.c:run_analysis
    pub fn run(
        &mut self,
        celt_mode: &CustomMode,
        input: &AnalysisInput<'_>,
        frame_size: usize,
        lsb_depth: u8,
    ) -> AnalysisInfo {
        let fs = self.fs as usize;
        let analysis_frame_size = input.frame_size() & !1;
        // More input would overwrite results in `info` before they are read.
        let analysis_frame_size = analysis_frame_size.min((DETECT_SIZE - 5) * fs / 50);
        let mut offset = self.analysis_offset;
        let mut pcm_len = analysis_frame_size.saturating_sub(self.analysis_offset);
        while pcm_len > 0 {
            self.analyze(celt_mode, input, pcm_len.min(fs / 50), offset, lsb_depth);
            offset += fs / 50;
            pcm_len = pcm_len.saturating_sub(fs / 50);
        }
        self.analysis_offset = analysis_frame_size - frame_size;
        self.get_info(frame_size)
    }
}
