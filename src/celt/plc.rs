//! Packet loss concealment.
// Upstream C: `celt/celt_decoder.c`

use core::cmp::Ordering;

use bytemuck::{Zeroable, must_cast_slice_mut};

#[cfg(feature = "deep-plc")]
use crate::celt::float_cast::float2int;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
#[cfg(feature = "deep-plc")]
use crate::dnn::spectrum::FRAME_SIZE;
use crate::{
    arch::Arch,
    celt::{
        arithmetic::Celt,
        comb_filter::{COMBFILTER_MINPERIOD, CombTaps},
        decoder::{DECODE_BUFFER_SIZE, Decoder, FrameContent, FrameType, synthesize},
        lpc::{LPC_ORDER, autocorrelation, compute_lpc},
        math::{Q15ONE, lcg_rand, sqrt},
        mode::BandRange,
        pitch,
        pitch::max32,
        time_frequency::BlockSize,
    },
};

/// The maximum pitch lag to allow in the pitch-based PLC, in samples at 48 kHz.
///
/// It's possible to save CPU time in the PLC pitch search by making this
/// smaller than [`MAX_PERIOD`](crate::celt::mode::MAX_PERIOD). The current
/// value corresponds to a pitch of 66.67 Hz.
// Upstream C: celt/celt_decoder.c:PLC_PITCH_LAG_MAX
pub(crate) const PLC_PITCH_LAG_MAX: usize = 720;

/// The minimum pitch lag to allow in the pitch-based PLC, in samples at 48 kHz.
///
/// This corresponds to a pitch of 480 Hz.
// Upstream C: celt/celt_decoder.c:PLC_PITCH_LAG_MIN
pub(crate) const PLC_PITCH_LAG_MIN: usize = 100;

/// The longest excitation of the concealment in samples, two pitch periods.
///
/// We want the excitation for 2 pitch periods in order to look for a decaying
/// signal. The windowed autocorrelation and the synthesis filter need less
/// scratch than this.
pub(crate) const MAX_EXC_LENGTH: usize = 2 * PLC_PITCH_LAG_MAX * pitch::MAX_QEXT_SCALE;

/// 10 ms frames of 16 kHz audio fed to the neural PLC when it takes over.
// Upstream C: celt/celt_decoder.c:PLC_UPDATE_FRAMES
#[cfg(feature = "deep-plc")]
const PLC_UPDATE_FRAMES: usize = 4;

// Upstream C: celt/celt_decoder.c:PLC_UPDATE_SAMPLES
#[cfg(feature = "deep-plc")]
pub(crate) const PLC_UPDATE_SAMPLES: usize = PLC_UPDATE_FRAMES * FRAME_SIZE;

// Upstream C: celt/celt_decoder.c:SINC_ORDER
#[cfg(feature = "deep-plc")]
const SINC_ORDER: usize = 48;

/// The 3:1 resampling filter between 48 kHz and 16 kHz.
///
/// The taps sum to 1, so upsampling multiplies by 3. They are the result `b` of
/// these steps in Octave:
///
/// ```text
/// h = cos(pi/2 * abs(sin([-24:24]/48 * pi * 23/24)).^2)
/// b = sinc([-24:24]/3 * 1.02) .* h
/// b = b / sum(b)
/// ```
// Upstream C: celt/celt_decoder.c:sinc_filter
#[cfg(feature = "deep-plc")]
const SINC_FILTER: [f32; SINC_ORDER + 1] = [
    4.2931e-05,
    -0.000190293,
    -0.000816132,
    -0.000637162,
    0.00141662,
    0.00354764,
    0.00184368,
    -0.00428274,
    -0.00856105,
    -0.0034003,
    0.00930201,
    0.0159616,
    0.00489785,
    -0.0169649,
    -0.0259484,
    -0.00596856,
    0.0286551,
    0.0405872,
    0.00649994,
    -0.0509284,
    -0.0716655,
    -0.00665212,
    0.134336,
    0.278927,
    0.339995,
    0.278927,
    0.134336,
    -0.00665212,
    -0.0716655,
    -0.0509284,
    0.00649994,
    0.0405872,
    0.0286551,
    -0.00596856,
    -0.0259484,
    -0.0169649,
    0.00489785,
    0.0159616,
    0.00930201,
    -0.0034003,
    -0.00856105,
    -0.00428274,
    0.00184368,
    0.00354764,
    0.00141662,
    -0.000637162,
    -0.000816132,
    -0.000190293,
    4.2931e-05,
];

/// Returns the pitch lag of the last decoded audio in samples.
///
/// A 96 kHz signal is searched like one at 48 kHz, so `qext_scale` 2 only gives even lags.
// Upstream C: celt/celt_decoder.c:celt_plc_pitch_search
fn plc_pitch_search<A: Celt>(
    ch0: &[A::Val32],
    ch1: Option<&[A::Val32]>,
    qext_scale: usize,
    scratch: &mut [A::Val32],
    _arch: Arch,
) -> usize {
    let mut lp_pitch_buf = [A::Val16::zeroed(); DECODE_BUFFER_SIZE >> 1];
    let ds_len = DECODE_BUFFER_SIZE >> 1;
    let factor = 2 * qext_scale;
    if let Some(ch1) = ch1 {
        A::pitch_downsample(
            &[&ch0[..ds_len * factor], &ch1[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            scratch,
            _arch,
        );
    } else {
        A::pitch_downsample(
            &[&ch0[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            scratch,
            _arch,
        );
    }
    let pitch_index = A::pitch_search(
        &lp_pitch_buf[PLC_PITCH_LAG_MAX >> 1..],
        &lp_pitch_buf,
        DECODE_BUFFER_SIZE - PLC_PITCH_LAG_MAX,
        PLC_PITCH_LAG_MAX - PLC_PITCH_LAG_MIN,
        scratch,
        _arch,
    );
    qext_scale * (PLC_PITCH_LAG_MAX - pitch_index)
}

impl<A: Celt> Decoder<A> {
    /// Applies the pre-filter to the MDCT overlap for the next frame of `n` samples, and folds it.
    ///
    /// The post-filter will be re-applied in the decoder after the MDCT
    /// overlap. The folding simulates TDAC on the concealed audio so that it
    /// blends with the MDCT of the next frame.
    // Upstream C: celt/celt_decoder.c:prefilter_and_fold
    pub(crate) fn prefilter_and_fold(&mut self, n: usize) {
        let mode = self.mode;
        let overlap = mode.overlap;
        let decode_buffer_size = self.buffer_size();
        let chan_stride = decode_buffer_size + overlap;
        // The overlap is at most 240 samples, in the 96 kHz mode.
        let mut etmp = [A::Val32::zeroed(); 240];
        let etmp = &mut etmp[..overlap];
        let window = A::window(mode);
        let [old, new] = self.postfilter_taps().map(|taps| CombTaps {
            gain: -taps.gain,
            ..taps
        });

        for c in 0..self.channels {
            let ch_off = c * chan_stride;

            // Apply the pre-filter to the MDCT overlap for the next frame because
            // the post-filter will be re-applied in the decoder after the MDCT overlap.
            A::comb_filter(
                etmp,
                &self.decode_mem[ch_off..ch_off + chan_stride],
                decode_buffer_size - n,
                old,
                new,
                &[],
                self.arch,
                mode.tap_spacing(),
            );

            // Simulate TDAC on the concealed audio so that it blends with the
            // MDCT of the next frame.
            for i in 0..overlap / 2 {
                self.decode_mem[ch_off + decode_buffer_size - n + i] =
                    A::scale(window[i], etmp[overlap - 1 - i])
                        + A::scale(window[overlap - i - 1], etmp[i]);
            }
        }
    }

    /// Conceals a lost frame of `short_mdct_size << lm` samples.
    ///
    /// The pitch of the last audio is repeated for up to 100 ms, and noise follows. A loaded model
    /// replaces both for up to 200 ms at complexity 5 or more, and for as long as DRED lasts.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_lost(
        &mut self,
        lm: i32,
        #[cfg(feature = "deep-plc")] mut lpcnet: Option<&mut PlcState>,
    ) {
        let channels = self.channels;
        let mode = self.mode;
        let nb_ebands = mode.nb_ebands;
        let overlap = mode.overlap;
        let ebands = mode.ebands;
        let decode_buffer_size = self.buffer_size();
        let max_period = self.max_period();
        let qext_scale = self.qext_scale();
        let chan_stride = decode_buffer_size + overlap;
        let window = A::window(mode);
        let short_mdct_size = mode.short_mdct_size;
        let n = short_mdct_size << lm;

        let loss_duration = self.loss_duration;
        let start = self.start;
        // The durations count short MDCTs of 2.5 ms. In a hybrid frame, `start` is above 0, and
        // SILK conceals the bands below it.
        let mut curr_frame_type = FrameType::PlcPeriodic;
        if self.plc_duration >= 40 || start != 0 || self.skip_plc {
            curr_frame_type = FrameType::PlcNoise;
        }
        #[cfg(feature = "deep-plc")]
        if start == 0
            && let Some(ref lpcnet) = lpcnet
            && lpcnet.loaded
            && mode.fs != 96000
        {
            if self.complexity >= 5 && self.plc_duration < 80 && !self.skip_plc {
                curr_frame_type = FrameType::PlcNeural;
            }
            #[cfg(feature = "dred")]
            if lpcnet.fec_fill_pos > lpcnet.fec_read_pos {
                curr_frame_type = FrameType::Dred;
            }
        }
        if curr_frame_type == FrameType::PlcNoise {
            let end = self.end;
            let eff_end = start.max(end.min(mode.eff_ebands as usize));
            for c in 0..channels {
                let ch_off = c * chan_stride;
                self.decode_mem
                    .copy_within(ch_off + n..ch_off + chan_stride, ch_off);
            }

            if self.prefilter_and_fold {
                self.prefilter_and_fold(n);
            }

            // The energies fall by 3 dB in 20 ms, but not below the background noise. The first
            // frame of noise adds the fall since the last packet, or at least 6 dB.
            let mut decay = A::multiple(1 << lm, A::glog(0.0625));
            if self.last_frame_type != FrameType::PlcNoise {
                decay += max32(
                    A::glog(1.0),
                    A::multiple(loss_duration.min(160) as i32, A::glog(0.0625)),
                );
            }
            for c in 0..channels {
                for i in start..end {
                    let idx = c * nb_ebands + i;
                    self.old_ebands[idx] =
                        if self.background_log_e[idx] > self.old_ebands[idx] - decay {
                            self.background_log_e[idx]
                        } else {
                            self.old_ebands[idx] - decay
                        };
                }
            }
            let mut seed = self.rng;
            for channel in self.scratch[..channels * n].chunks_exact_mut(n) {
                for i in start..eff_end {
                    let band =
                        &mut channel[(ebands[i] as usize) << lm..(ebands[i + 1] as usize) << lm];
                    for sample in &mut *band {
                        seed = lcg_rand(seed);
                        *sample = A::noise(seed);
                    }
                    A::renormalise_vector(band, A::Q31ONE, self.arch);
                }
            }
            self.rng = seed;
            let out_syn_off = decode_buffer_size - n;
            let (ch0, ch1) = self.decode_mem.split_at_mut(chan_stride);
            synthesize::<A>(
                &BandRange {
                    mode,
                    start,
                    end: eff_end,
                    lm,
                    channels,
                },
                &mut self.scratch,
                &mut ch0[out_syn_off..],
                (channels == 2).then(|| &mut ch1[out_syn_off..]),
                &self.old_ebands,
                BlockSize::Long,
                self.downsample,
                FrameContent::Bands,
                self.arch,
                #[cfg(feature = "qext")]
                None,
            );
            // Run the postfilter with the last parameters.
            for c in 0..channels {
                self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
                self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
                let [old, current] = self.postfilter_taps();
                let channel = &mut self.decode_mem[c * chan_stride..(c + 1) * chan_stride];
                A::comb_filter_inplace(
                    &mut channel[..out_syn_off + short_mdct_size],
                    out_syn_off,
                    old,
                    current,
                    &window[..overlap],
                    self.arch,
                    mode.tap_spacing(),
                );
                if lm != 0 {
                    A::comb_filter_inplace(
                        &mut channel[..out_syn_off + n],
                        out_syn_off + short_mdct_size,
                        current,
                        current,
                        &window[..overlap],
                        self.arch,
                        mode.tap_spacing(),
                    );
                }
            }
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
            self.prefilter_and_fold = false;
            // The periodic and the neural concealment wait for two consecutive packets.
            self.skip_plc = true;
        } else {
            let mut fade = A::Q15ONE;
            #[cfg(feature = "deep-plc")]
            let curr_neural = curr_frame_type.is_neural();
            #[cfg(feature = "deep-plc")]
            let last_neural = self.last_frame_type.is_neural();
            // Consecutive frames of the same concealment keep the lag, the LPC coefficients and the
            // decay.
            let need_pitch_search = {
                #[cfg(feature = "deep-plc")]
                {
                    self.last_frame_type != FrameType::PlcPeriodic && !(last_neural && curr_neural)
                }
                #[cfg(not(feature = "deep-plc"))]
                {
                    self.last_frame_type != FrameType::PlcPeriodic
                }
            };
            if need_pitch_search {
                let (ch0, ch1_region) = self.decode_mem.split_at_mut(chan_stride);
                self.last_pitch_index = plc_pitch_search::<A>(
                    &ch0[..decode_buffer_size],
                    if channels == 2 {
                        Some(&ch1_region[..decode_buffer_size])
                    } else {
                        None
                    },
                    qext_scale,
                    &mut self.scratch,
                    self.arch,
                );
            } else if self.plc_duration * short_mdct_size >= self.last_pitch_index {
                fade = A::q15(0.8);
            }
            #[cfg(feature = "deep-plc")]
            if curr_neural
                && !last_neural
                && let Some(lpcnet) = lpcnet.as_deref_mut()
            {
                A::update_plc_state(
                    lpcnet,
                    &self.decode_mem,
                    chan_stride,
                    &mut self.plc_preemphasis_mem,
                    channels,
                );
            }
            let period = self.last_pitch_index;
            // The energies of two pitch periods show whether the signal decays. A short period may
            // have multiples up to `max_period`.
            let exc_length = max_period.max(2 * period);
            let mut sig_buf = [A::Val16::zeroed(); LPC_ORDER + MAX_EXC_LENGTH];
            let sig_buf = &mut sig_buf[..LPC_ORDER + exc_length];
            // The overlap is at most 240 samples, in the 96 kHz mode.
            let mut old_overlap = [A::Val32::zeroed(); 240 / 2];
            let old_overlap = &mut old_overlap[..overlap / 2];
            let mut etmp = [A::Val32::zeroed(); 240];
            let etmp = &mut etmp[..overlap];
            let [postfilter, _] = self.postfilter_taps();
            let prefilter = CombTaps {
                gain: -postfilter.gain,
                ..postfilter
            };
            let follows_packet = self.last_frame_type == FrameType::Normal;
            let scratch = must_cast_slice_mut::<A::Val32, A::Val16>(&mut self.scratch);
            for c in 0..channels {
                let ch_off = c * chan_stride;
                let lpc = &mut self.lpc[c * LPC_ORDER..(c + 1) * LPC_ORDER];
                let decoded = &self.decode_mem[ch_off..ch_off + decode_buffer_size];
                for (sig, &x) in sig_buf
                    .iter_mut()
                    .zip(&decoded[decode_buffer_size - exc_length - LPC_ORDER..])
                {
                    *sig = A::round_signal(x);
                }
                let sig = &sig_buf[LPC_ORDER..];
                if need_pitch_search {
                    A::plc_lpc(
                        lpc,
                        &sig[exc_length - max_period..],
                        &window[..overlap],
                        qext_scale,
                        scratch,
                        self.arch,
                    );
                }
                let exc = &mut scratch[..exc_length];
                A::fir::<LPC_ORDER>(sig_buf, lpc, exc, self.arch);
                let decay = &mut self.plc_decay[c];
                // Several periods are repeated together, so that a short sequence does not repeat
                // too often.
                let pitch_index = period
                    * A::similar_periods(exc, period, need_pitch_search.then_some(&mut *decay));
                if follows_packet {
                    old_overlap.copy_from_slice(
                        &self.decode_mem[ch_off + decode_buffer_size..][..overlap / 2],
                    );
                }
                self.decode_mem
                    .copy_within(ch_off + n..ch_off + decode_buffer_size, ch_off);
                let extrapolation_offset = exc_length - pitch_index;
                // The next frame overlaps the last `overlap` samples.
                let extrapolation_len = n + overlap;
                let mut lpc_mem = [A::Val16::zeroed(); LPC_ORDER];
                for (i, mem) in lpc_mem.iter_mut().enumerate() {
                    *mem =
                        A::round_signal(self.decode_mem[ch_off + decode_buffer_size - n - 1 - i]);
                }
                let out =
                    &mut self.decode_mem[ch_off + decode_buffer_size - n..][..extrapolation_len];
                let energy = A::repeat_excitation(
                    out,
                    &exc[extrapolation_offset..],
                    &sig[extrapolation_offset..],
                    fade,
                    *decay,
                );
                A::iir::<LPC_ORDER>(
                    out,
                    extrapolation_len,
                    lpc,
                    &mut lpc_mem,
                    scratch,
                    self.arch,
                );
                A::limit_energy(out, energy, &window[..overlap]);
                // The last packet also holds folded audio of the first 2.5 ms. The extrapolation is
                // folded too, without the postfilter, and both overlap like two decoded frames.
                if follows_packet {
                    let channel = &mut self.decode_mem[ch_off..ch_off + chan_stride];
                    let start = decode_buffer_size - n;
                    A::comb_filter(
                        etmp,
                        channel,
                        start,
                        prefilter,
                        prefilter,
                        &[],
                        self.arch,
                        mode.tap_spacing(),
                    );
                    A::blend_overlap(
                        &mut channel[start..start + overlap],
                        old_overlap,
                        etmp,
                        &window[..overlap],
                    );
                    A::comb_filter_inplace(
                        &mut channel[..start + overlap],
                        start,
                        postfilter,
                        postfilter,
                        &[],
                        self.arch,
                        mode.tap_spacing(),
                    );
                }
            }
            #[cfg(feature = "deep-plc")]
            if curr_neural && let Some(lpcnet) = lpcnet {
                A::conceal_neural(self, n, lpcnet);
            }
            self.prefilter_and_fold = true;
        }
        self.loss_duration = 10000.min(loss_duration + (1 << lm));
        self.plc_duration = 10000.min(self.plc_duration + (1 << lm));
        // After DRED, a loss starts again with the pitch or the neural PLC.
        #[cfg(feature = "dred")]
        if curr_frame_type == FrameType::Dred {
            self.plc_duration = 0;
            self.skip_plc = false;
        }
        self.last_frame_type = curr_frame_type;
    }
}

#[cfg(feature = "deep-plc")]
impl Decoder {
    /// Replaces the last `n` samples and the overlap by the output of the neural PLC.
    // Upstream C: celt/celt_decoder.c:celt_decode_lost
    pub(crate) fn conceal_neural(&mut self, n: usize, lpcnet: &mut PlcState) {
        use crate::dnn::spectrum::{FRAME_SIZE, PREEMPHASIS};

        let channels = self.channels;
        let overlap = self.mode.overlap;
        let window = self.mode.window;
        let decode_buffer_size = self.buffer_size();
        let chan_stride = decode_buffer_size + overlap;
        let last_neural = self.last_frame_type.is_neural();
        let base = decode_buffer_size - n;
        // The periodic concealment's first `overlap` samples, kept for the cross-fade.
        let mut buf_copy = [0f32; 2 * 240];
        for c in 0..channels {
            let start = c * chan_stride + base;
            buf_copy[c * overlap..(c + 1) * overlap]
                .copy_from_slice(&self.decode_mem[start..start + overlap]);
        }
        // The PLC covers the frame, the resampling delay and the overlap at the end.
        let samples_needed16k = (n + SINC_ORDER + overlap) / 3;
        if !last_neural {
            self.plc_fill = 0;
        }
        while self.plc_fill < samples_needed16k {
            let fill = self.plc_fill;
            lpcnet.conceal(&mut self.plc_pcm[fill..fill + FRAME_SIZE], self.arch);
            self.plc_fill += FRAME_SIZE;
        }
        let buf = &mut self.decode_mem[..chan_stride];
        let pcm16k = &self.plc_pcm;
        let tap = |pcm: i16, coef: f32| (3 * i32::from(pcm)) as f32 * coef;
        for i in 0..(n + overlap) / 3 {
            let mut sum = 0f32;
            for j in 0..17 {
                sum += tap(pcm16k[i + j], SINC_FILTER[3 * j]);
            }
            buf[base + 3 * i] = sum;
            let mut sum = 0f32;
            for j in 0..16 {
                sum += tap(pcm16k[i + j + 1], SINC_FILTER[3 * j + 2]);
            }
            buf[base + 3 * i + 1] = sum;
            let mut sum = 0f32;
            for j in 0..16 {
                sum += tap(pcm16k[i + j + 1], SINC_FILTER[3 * j + 1]);
            }
            buf[base + 3 * i + 2] = sum;
        }
        self.plc_pcm.copy_within(n / 3..self.plc_fill, 0);
        self.plc_fill -= n / 3;
        let buf = &mut self.decode_mem[..chan_stride];
        for sample in &mut buf[base..base + n] {
            let tmp = *sample;
            *sample -= PREEMPHASIS * self.plc_preemphasis_mem;
            self.plc_preemphasis_mem = tmp;
        }
        let mut overlap_mem = self.plc_preemphasis_mem;
        for sample in &mut buf[decode_buffer_size..decode_buffer_size + overlap] {
            let tmp = *sample;
            *sample -= PREEMPHASIS * overlap_mem;
            overlap_mem = tmp;
        }
        // The neural PLC is mono, so both channels get its output.
        if channels == 2 {
            self.decode_mem
                .copy_within(..decode_buffer_size + overlap, chan_stride);
        }
        // The first neural frame fades in from the periodic concealment over 2.5 ms.
        if !last_neural {
            for c in 0..channels {
                let start = c * chan_stride + base;
                for i in 0..overlap {
                    self.decode_mem[start + i] = (1.0 - window[i]) * buf_copy[c * overlap + i]
                        + window[i] * self.decode_mem[start + i];
                }
            }
        }
    }
}

/// Computes the coefficients of the concealment from the last decoded audio.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
pub(crate) fn plc_lpc(
    lpc: &mut [f32],
    sig: &[f32],
    window: &[f32],
    qext_scale: usize,
    scratch: &mut [f32],
    arch: Arch,
) {
    let mut ac: [f32; 25] = [0.; 25];
    autocorrelation(
        sig,
        &mut ac,
        Some(window),
        window.len(),
        LPC_ORDER,
        scratch,
        arch,
    );
    // This adds a noise floor of -40 dB.
    ac[0] *= 1.0001f32;
    // Lag windowing stabilizes the recursion of `compute_lpc`.
    for i in 1..=LPC_ORDER {
        ac[i] -= ac[i] * (0.008f32 * 0.008f32) * i as f32 * i as f32;
    }
    // Most signals at 96 kHz are almost empty above 24 kHz, which alone gives a prediction gain of
    // 20 to 25 dB.
    let min_error = if qext_scale == 2 { 3e-5f32 } else { 0.001f32 };
    compute_lpc(lpc, &ac, min_error);
}

/// Returns how many periods at the end of `exc` have an energy within 6 dB of that of the last one.
///
/// `decay` receives the gain from the second last period to the last one.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
#[must_use]
pub(crate) fn similar_periods(exc: &[f32], period: usize, decay: Option<&mut f32>) -> usize {
    // Energy of the `k`th last period.
    let energy = |k: usize| {
        let mut sum: f32 = 1.0;
        for &e in &exc[exc.len() - k * period..][..period] {
            sum += e * e;
        }
        sum
    };
    let last_energy = energy(1);
    if let Some(decay) = decay {
        // A signal that decays keeps its decay, so that the concealment adds no energy.
        let e2 = energy(2);
        let e1 = if last_energy < e2 { last_energy } else { e2 };
        *decay = sqrt(e1 / e2);
    }
    let mut periods = 1;
    while periods < exc.len() / period {
        let energy = energy(periods + 1);
        if energy < 0.25f32 * last_energy || last_energy < 0.25f32 * energy {
            break;
        }
        periods += 1;
    }
    periods
}

/// Fills `out` with copies of the excitation that fade by `decay`, and returns their energy.
///
/// The energy is that of `sig`, the decoded audio the excitation comes from, with the same fade.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
pub(crate) fn repeat_excitation(
    out: &mut [f32],
    exc: &[f32],
    sig: &[f32],
    fade: f32,
    decay: f32,
) -> f32 {
    let mut attenuation: f32 = fade * decay;
    let mut j = 0;
    let mut s1: f32 = 0.0;
    for out in out {
        if j >= exc.len() {
            j -= exc.len();
            attenuation *= decay;
        }
        *out = attenuation * exc[j];
        let tmp = attenuation * sig[j];
        s1 += tmp * tmp;
        j += 1;
    }
    s1
}

/// Attenuates the output of the synthesis filter if it has more energy than `s1`.
///
/// The gain fades in over the length of `window`.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
pub(crate) fn limit_energy(out: &mut [f32], s1: f32, window: &[f32]) {
    let mut s2: f32 = 0.0;
    for &sample in &*out {
        s2 += sample * sample;
    }
    // The synthesis has too much energy if the signal changed within the last periods. A NaN from
    // the filter takes the first branch.
    if s1.partial_cmp(&(0.2f32 * s2)) != Some(Ordering::Greater) {
        out.fill(0.0);
    } else if s1 < s2 {
        // Upstream's SHR32(S1,1) is a no-op in the float build.
        let ratio: f32 = sqrt((s1 + 1.0) / (s2 + 1.0));
        let (faded, rest) = out.split_at_mut(window.len());
        for (sample, &w) in faded.iter_mut().zip(window) {
            *sample *= Q15ONE - w * (1.0f32 - ratio);
        }
        for sample in rest {
            *sample *= ratio;
        }
    }
}

/// Folds the extrapolation in `etmp`, and overlaps it with the folded audio in `old_overlap`.
///
/// `old_overlap` has half the length of the other slices.
// Upstream C: celt/celt_decoder.c:celt_decode_lost
pub(crate) fn blend_overlap(out: &mut [f32], old_overlap: &[f32], etmp: &[f32], window: &[f32]) {
    let overlap = window.len();
    for i in 0..overlap / 2 {
        let w1 = window[i];
        let w2 = window[overlap - 1 - i];
        let x2 = old_overlap[i];
        let x1 = w2 * etmp[overlap - 1 - i] - w1 * etmp[i];
        out[i] = w2 * x2 - w1 * x1;
        out[overlap - 1 - i] = w1 * x2 + w2 * x1;
    }
}

/// Feeds the last 40 ms of decoded audio, resampled to 16 kHz, to the neural PLC.
// Upstream C: celt/celt_decoder.c:update_plc_state
#[cfg(feature = "deep-plc")]
pub(crate) fn update_plc_state(
    lpcnet: &mut PlcState,
    decode_mem: &[f32],
    chan_stride: usize,
    plc_preemphasis_mem: &mut f32,
    channels: usize,
) {
    use crate::dnn::spectrum::{FRAME_SIZE, PREEMPHASIS};

    let mut buf48k = [0f32; DECODE_BUFFER_SIZE];
    if channels == 1 {
        buf48k.copy_from_slice(&decode_mem[..DECODE_BUFFER_SIZE]);
    } else {
        for (i, sample) in buf48k.iter_mut().enumerate() {
            // Upstream halves the sum with the double `.5`.
            *sample = (0.5 * f64::from(decode_mem[i] + decode_mem[chan_stride + i])) as f32;
        }
    }
    for i in 1..DECODE_BUFFER_SIZE {
        buf48k[i] += PREEMPHASIS * buf48k[i - 1];
    }
    *plc_preemphasis_mem = buf48k[DECODE_BUFFER_SIZE - 1];
    let offset = DECODE_BUFFER_SIZE - SINC_ORDER - 1 - 3 * (PLC_UPDATE_SAMPLES - 1);
    let mut buf16k = [0i16; PLC_UPDATE_SAMPLES];
    for (i, out) in buf16k.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (j, &tap) in SINC_FILTER.iter().enumerate() {
            sum += buf48k[3 * i + j + offset] * tap;
        }
        let low = if -32767.0 > sum { -32767.0 } else { sum };
        let clamped = if 32767.0 < low { 32767.0 } else { low };
        *out = float2int(clamped) as i16;
    }
    lpcnet.reset_state();
    for frame in buf16k.chunks_exact(FRAME_SIZE) {
        lpcnet.update(frame);
    }
}
