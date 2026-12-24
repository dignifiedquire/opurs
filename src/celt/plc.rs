//! Packet loss concealment.
//!
//! Upstream C: `celt/celt_decoder.c`

use std::cmp::Ordering;

#[cfg(feature = "deep-plc")]
use crate::celt::decoder::FRAME_DRED;
#[cfg(feature = "deep-plc")]
use crate::celt::decoder::FRAME_PLC_NEURAL;
#[cfg(feature = "deep-plc")]
use crate::celt::float_cast::float2int;
#[cfg(feature = "deep-plc")]
use crate::dnn::plc::PlcState;
#[cfg(feature = "deep-plc")]
use crate::dnn::spectrum::FRAME_SIZE;
use crate::{
    arch::Arch,
    celt::{
        comb_filter::{COMBFILTER_MINPERIOD, comb_filter, comb_filter_inplace},
        decoder::{
            DECODE_BUFFER_SIZE, Decoder, FRAME_PLC_NOISE, FRAME_PLC_PERIODIC,
            PLC_FILTER_SCRATCH_SIZE, synthesize,
        },
        lpc::{LPC_ORDER, autocorrelation, compute_lpc, fir, iir},
        math::{Q15ONE, lcg_rand, sqrt},
        pitch,
        vq::renormalise_vector,
    },
};

/// Upstream C: celt/celt_decoder.c:PLC_PITCH_LAG_MAX
pub(crate) const PLC_PITCH_LAG_MAX: i32 = 720;

/// Upstream C: celt/celt_decoder.c:PLC_PITCH_LAG_MIN
pub(crate) const PLC_PITCH_LAG_MIN: i32 = 100;

/// 10 ms frames of 16 kHz audio fed to the neural PLC when it takes over.
///
/// Upstream C: celt/celt_decoder.c:PLC_UPDATE_FRAMES
#[cfg(feature = "deep-plc")]
const PLC_UPDATE_FRAMES: usize = 4;

/// Upstream C: celt/celt_decoder.c:PLC_UPDATE_SAMPLES
#[cfg(feature = "deep-plc")]
pub(crate) const PLC_UPDATE_SAMPLES: usize = PLC_UPDATE_FRAMES * FRAME_SIZE;

/// Upstream C: celt/celt_decoder.c:SINC_ORDER
#[cfg(feature = "deep-plc")]
const SINC_ORDER: usize = 48;

/// The 3:1 resampling filter between 48 kHz and 16 kHz.
///
/// Upstream C: celt/celt_decoder.c:sinc_filter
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

/// Upstream C: celt/celt_decoder.c:celt_plc_pitch_search
fn plc_pitch_search(
    ch0: &[f32],
    ch1: Option<&[f32]>,
    qext_scale: i32,
    scratch: &mut [f32],
    _arch: Arch,
) -> i32 {
    let mut lp_pitch_buf: [f32; DECODE_BUFFER_SIZE >> 1] = [0.; DECODE_BUFFER_SIZE >> 1];
    let ds_len = DECODE_BUFFER_SIZE >> 1;
    let factor = (2 * qext_scale) as usize;
    if let Some(ch1) = ch1 {
        pitch::pitch_downsample(
            &[&ch0[..ds_len * factor], &ch1[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            _arch,
        );
    } else {
        pitch::pitch_downsample(
            &[&ch0[..ds_len * factor]],
            &mut lp_pitch_buf,
            ds_len,
            factor,
            _arch,
        );
    }
    let mut pitch_index = pitch::pitch_search(
        &lp_pitch_buf[(PLC_PITCH_LAG_MAX >> 1) as usize..],
        &lp_pitch_buf,
        DECODE_BUFFER_SIZE as i32 - PLC_PITCH_LAG_MAX,
        PLC_PITCH_LAG_MAX - PLC_PITCH_LAG_MIN,
        scratch,
        _arch,
    );
    pitch_index = PLC_PITCH_LAG_MAX - pitch_index;
    qext_scale * pitch_index
}

impl Decoder {
    /// Upstream C: celt/celt_decoder.c:prefilter_and_fold
    pub(crate) fn prefilter_and_fold(&mut self, n_i32: i32) {
        let coded_channels = self.channels as i32;
        let mode = self.mode;
        let overlap = mode.overlap as i32;
        let overlap_u = overlap as usize;
        let decode_buffer_size = self.buffer_size();
        let chan_stride = decode_buffer_size + overlap_u;
        let n = n_i32 as usize;
        // The overlap is at most 240 samples, in the 96 kHz mode.
        let mut etmp = [0.0f32; 240];
        let etmp = &mut etmp[..overlap_u];

        let mut c = 0;
        loop {
            let ch_off = c as usize * chan_stride;

            // Apply the pre-filter to the MDCT overlap for the next frame because
            // the post-filter will be re-applied in the decoder after the MDCT overlap.
            comb_filter(
                etmp,
                0,
                &self.decode_mem[ch_off..ch_off + chan_stride],
                decode_buffer_size - n,
                self.postfilter_period_old,
                self.postfilter_period,
                overlap,
                -self.postfilter_gain_old,
                -self.postfilter_gain,
                self.postfilter_tapset_old,
                self.postfilter_tapset,
                &[],
                0,
                self.arch,
            );

            // Simulate TDAC on the concealed audio so that it blends with the
            // MDCT of the next frame.
            for i in 0..overlap_u / 2 {
                self.decode_mem[ch_off + decode_buffer_size - n + i] = mode.window[i]
                    * etmp[overlap_u - 1 - i]
                    + mode.window[overlap_u - i - 1] * etmp[i];
            }

            c += 1;
            if c >= coded_channels {
                break;
            }
        }
    }

    /// Upstream C: celt/celt_decoder.c:celt_decode_lost
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_lost(
        &mut self,
        n_i32: i32,
        lm: i32,
        #[cfg(feature = "deep-plc")] mut lpcnet: Option<&mut PlcState>,
    ) {
        let channels: i32 = self.channels as i32;
        let mode = self.mode;
        let nb_ebands = mode.nb_ebands as i32;
        let overlap = mode.overlap as i32;
        let overlap_u = overlap as usize;
        let ebands = &mode.ebands;
        let decode_buffer_size = self.buffer_size();
        let max_period = self.max_period();
        let qext_scale = self.qext_scale();
        let chan_stride = decode_buffer_size + overlap_u;
        let n = n_i32 as usize;

        let loss_duration = self.loss_duration;
        let start = self.start;
        let mut curr_frame_type = FRAME_PLC_PERIODIC;
        if self.plc_duration >= 40 || start != 0 || self.skip_plc != 0 {
            curr_frame_type = FRAME_PLC_NOISE;
        }
        #[cfg(feature = "deep-plc")]
        if start == 0
            && let Some(ref lpcnet) = lpcnet
            && lpcnet.loaded
            && mode.fs != 96000
        {
            if self.complexity >= 5 && self.plc_duration < 80 && self.skip_plc == 0 {
                curr_frame_type = FRAME_PLC_NEURAL;
            }
            #[cfg(feature = "dred")]
            if lpcnet.fec_fill_pos > lpcnet.fec_read_pos {
                curr_frame_type = FRAME_DRED;
            }
        }
        if curr_frame_type == FRAME_PLC_NOISE {
            let end = self.end;
            let eff_end = if start
                > (if end < mode.eff_ebands {
                    end
                } else {
                    mode.eff_ebands
                }) {
                start
            } else if end < mode.eff_ebands {
                end
            } else {
                mode.eff_ebands
            };
            // Shift decode_mem for each channel (before energy decay)
            let mut c = 0;
            loop {
                let ch_off = c as usize * chan_stride;
                let shift_len = decode_buffer_size - n + overlap_u;
                self.decode_mem
                    .copy_within(ch_off + n..ch_off + n + shift_len, ch_off);
                c += 1;
                if c >= channels {
                    break;
                }
            }

            if self.prefilter_and_fold != 0 {
                self.prefilter_and_fold(n_i32);
            }

            let decay: f32 = if loss_duration == 0 { 1.5f32 } else { 0.5f32 };
            c = 0;
            loop {
                let mut i = start;
                while i < end {
                    let idx = (c * nb_ebands + i) as usize;
                    self.old_ebands[idx] =
                        if self.background_log_e[idx] > self.old_ebands[idx] - decay {
                            self.background_log_e[idx]
                        } else {
                            self.old_ebands[idx] - decay
                        };
                    i += 1;
                }
                c += 1;
                if c >= channels {
                    break;
                }
            }
            let mut seed = self.rng;
            let x = &mut self.scratch[..(channels * n_i32) as usize];
            c = 0;
            while c < channels {
                let mut i = start;
                while i < eff_end {
                    let boffs = (n_i32 * c + (i32::from(ebands[i as usize]) << lm)) as usize;
                    let blen = ((i32::from(ebands[(i + 1) as usize])
                        - i32::from(ebands[i as usize]))
                        << lm) as usize;
                    let mut j = 0;
                    while j < blen {
                        seed = lcg_rand(seed);
                        x[boffs + j] = (seed as i32 >> 20) as f32;
                        j += 1;
                    }
                    renormalise_vector(&mut x[boffs..boffs + blen], blen as i32, Q15ONE, self.arch);
                    i += 1;
                }
                c += 1;
            }
            self.rng = seed;
            {
                let out_syn_off = decode_buffer_size - n;
                let (ch0, ch1_region) = self.decode_mem.split_at_mut(chan_stride);
                synthesize(
                    mode,
                    &mut self.scratch,
                    &mut ch0[out_syn_off..],
                    if channels >= 2 {
                        &mut ch1_region[out_syn_off..chan_stride]
                    } else {
                        &mut []
                    },
                    &self.old_ebands[..(channels * nb_ebands) as usize],
                    start,
                    eff_end,
                    channels,
                    channels,
                    0,
                    lm,
                    self.downsample,
                    0,
                    #[cfg(feature = "qext")]
                    None,
                    #[cfg(feature = "qext")]
                    &[],
                    #[cfg(feature = "qext")]
                    0,
                );
            }
            // Run the postfilter with the last parameters
            {
                let mut c = 0;
                loop {
                    self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
                    self.postfilter_period_old =
                        self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
                    let ch_off = c as usize * chan_stride;
                    let out_syn_off = decode_buffer_size - n;
                    let dm_slice = &mut self.decode_mem[ch_off..ch_off + chan_stride];
                    comb_filter_inplace(
                        dm_slice,
                        out_syn_off,
                        self.postfilter_period_old,
                        self.postfilter_period,
                        mode.short_mdct_size,
                        self.postfilter_gain_old,
                        self.postfilter_gain,
                        self.postfilter_tapset_old,
                        self.postfilter_tapset,
                        &mode.window[..overlap as usize],
                        overlap,
                        self.arch,
                    );
                    if lm != 0 {
                        comb_filter_inplace(
                            dm_slice,
                            out_syn_off + mode.short_mdct_size as usize,
                            self.postfilter_period,
                            self.postfilter_period,
                            n_i32 - mode.short_mdct_size,
                            self.postfilter_gain,
                            self.postfilter_gain,
                            self.postfilter_tapset,
                            self.postfilter_tapset,
                            &mode.window[..overlap as usize],
                            overlap,
                            self.arch,
                        );
                    }
                    c += 1;
                    if c >= channels {
                        break;
                    }
                }
                self.postfilter_period_old = self.postfilter_period;
                self.postfilter_gain_old = self.postfilter_gain;
                self.postfilter_tapset_old = self.postfilter_tapset;
            }
            self.prefilter_and_fold = 0;
            // Skip regular PLC until we get two consecutive packets.
            self.skip_plc = 1;
        } else {
            let mut fade: f32 = Q15ONE;
            let pitch_index: i32;
            #[cfg(feature = "deep-plc")]
            let curr_neural = curr_frame_type == FRAME_PLC_NEURAL || curr_frame_type == FRAME_DRED;
            #[cfg(feature = "deep-plc")]
            let last_neural =
                self.last_frame_type == FRAME_PLC_NEURAL || self.last_frame_type == FRAME_DRED;
            let need_pitch_search = {
                #[cfg(feature = "deep-plc")]
                {
                    self.last_frame_type != FRAME_PLC_PERIODIC && !(last_neural && curr_neural)
                }
                #[cfg(not(feature = "deep-plc"))]
                {
                    self.last_frame_type != FRAME_PLC_PERIODIC
                }
            };
            if need_pitch_search {
                let (ch0, ch1_region) = self.decode_mem.split_at_mut(chan_stride);
                pitch_index = plc_pitch_search(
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
                self.last_pitch_index = pitch_index;
            } else {
                pitch_index = self.last_pitch_index;
                fade = 0.8f32;
            }
            #[cfg(feature = "deep-plc")]
            if curr_neural
                && !last_neural
                && let Some(lpcnet) = lpcnet.as_deref_mut()
            {
                update_plc_state(
                    lpcnet,
                    &self.decode_mem,
                    chan_stride,
                    &mut self.plc_preemphasis_mem,
                    channels as usize,
                );
            }
            let exc_length: i32 = if 2 * pitch_index < max_period {
                2 * pitch_index
            } else {
                max_period
            };
            // max_period: 1024 (std) or 2048 (QEXT). LPC_ORDER=24. Max: 2048+24=2072.
            const MAX_EXC: usize = 2072;
            debug_assert!((max_period as usize) + LPC_ORDER <= MAX_EXC);
            let mut _exc = [0.0f32; MAX_EXC];
            debug_assert!((exc_length as usize) <= MAX_EXC);
            let fir_tmp = &mut self.scratch[..PLC_FILTER_SCRATCH_SIZE];
            // exc = _exc[LPC_ORDER..], so exc[i] = _exc[LPC_ORDER + i]
            let exc_off = LPC_ORDER;
            let window = mode.window;
            let mut c = 0;
            loop {
                let ch_off = c as usize * chan_stride;
                // Copy exc data from decode_mem channel
                {
                    let mut i = 0;
                    while i < max_period as usize + LPC_ORDER {
                        _exc[i] = self.decode_mem
                            [ch_off + decode_buffer_size - max_period as usize - LPC_ORDER + i];
                        i += 1;
                    }
                }
                if need_pitch_search {
                    let mut ac: [f32; 25] = [0.; 25];
                    autocorrelation(
                        &_exc[exc_off..exc_off + max_period as usize],
                        &mut ac,
                        Some(&window[..overlap_u]),
                        overlap_u,
                        LPC_ORDER,
                        fir_tmp,
                        self.arch,
                    );
                    ac[0] *= 1.0001f32;
                    let mut i = 1i32;
                    while i <= LPC_ORDER as i32 {
                        ac[i as usize] -=
                            ac[i as usize] * (0.008f32 * 0.008f32) * i as f32 * i as f32;
                        i += 1;
                    }
                    let lpc_start = c as usize * LPC_ORDER;
                    compute_lpc(&mut self.lpc[lpc_start..lpc_start + LPC_ORDER], &ac);
                }
                {
                    let fir_n = exc_length as usize;
                    let fir_start = max_period as usize - fir_n;
                    let fir_x = &_exc[fir_start..fir_start + LPC_ORDER + fir_n];
                    let lpc_start = c as usize * LPC_ORDER;
                    fir(
                        fir_x,
                        &self.lpc[lpc_start..lpc_start + LPC_ORDER],
                        &mut fir_tmp[..fir_n],
                        LPC_ORDER,
                        self.arch,
                    );
                }
                // Copy filtered result back to exc buffer
                {
                    let dst_start = exc_off + max_period as usize - exc_length as usize;
                    _exc[dst_start..dst_start + exc_length as usize]
                        .copy_from_slice(&fir_tmp[..exc_length as usize]);
                }
                let mut e1: f32 = 1.0;
                let mut e2: f32 = 1.0;
                let decay_length = exc_length >> 1;
                {
                    let mut i = 0;
                    while i < decay_length {
                        let e = _exc[exc_off + (max_period - decay_length + i) as usize];
                        e1 += e * e;
                        let e = _exc[exc_off + (max_period - 2 * decay_length + i) as usize];
                        e2 += e * e;
                        i += 1;
                    }
                }
                e1 = if e1 < e2 { e1 } else { e2 };
                let decay_0: f32 = sqrt(e1 / e2);
                self.decode_mem
                    .copy_within(ch_off + n..ch_off + decode_buffer_size, ch_off);
                let extrapolation_offset = max_period - pitch_index;
                let extrapolation_len = n_i32 + overlap;
                let mut attenuation: f32 = fade * decay_0;
                let mut j_0 = 0i32;
                let mut i = j_0;
                let mut s1: f32 = 0.0;
                while i < extrapolation_len {
                    if j_0 >= pitch_index {
                        j_0 -= pitch_index;
                        attenuation *= decay_0;
                    }
                    self.decode_mem[ch_off + decode_buffer_size - n + i as usize] =
                        attenuation * _exc[exc_off + (extrapolation_offset + j_0) as usize];
                    let tmp =
                        self.decode_mem[ch_off + decode_buffer_size - max_period as usize - n
                            + (extrapolation_offset + j_0) as usize];
                    s1 += tmp * tmp;
                    i += 1;
                    j_0 += 1;
                }
                let mut lpc_mem: [f32; 24] = [0.; 24];
                {
                    let mut i = 0;
                    while i < LPC_ORDER {
                        lpc_mem[i] = self.decode_mem[ch_off + decode_buffer_size - n - 1 - i];
                        i += 1;
                    }
                }
                {
                    let lpc_start = c as usize * LPC_ORDER;
                    let iir_start = ch_off + decode_buffer_size - n;
                    let iir_buf =
                        &mut self.decode_mem[iir_start..iir_start + extrapolation_len as usize];
                    iir(
                        iir_buf,
                        extrapolation_len as usize,
                        &self.lpc[lpc_start..lpc_start + LPC_ORDER],
                        LPC_ORDER,
                        &mut lpc_mem,
                        fir_tmp,
                        self.arch,
                    );
                }
                let mut s2: f32 = 0.0;
                {
                    let mut i = 0;
                    while i < extrapolation_len {
                        let tmp_0: f32 =
                            self.decode_mem[ch_off + decode_buffer_size - n + i as usize];
                        s2 += tmp_0 * tmp_0;
                        i += 1;
                    }
                }
                if s1.partial_cmp(&(0.2f32 * s2)) != Some(Ordering::Greater) {
                    let mut i = 0;
                    while i < extrapolation_len {
                        self.decode_mem[ch_off + decode_buffer_size - n + i as usize] = 0.0;
                        i += 1;
                    }
                } else if s1 < s2 {
                    // Upstream's SHR32(S1,1) is a no-op in the float build.
                    let ratio: f32 = sqrt((s1 + 1.0) / (s2 + 1.0));
                    let mut i = 0;
                    while i < overlap {
                        let tmp_g: f32 = Q15ONE - window[i as usize] * (1.0f32 - ratio);
                        self.decode_mem[ch_off + decode_buffer_size - n + i as usize] *= tmp_g;
                        i += 1;
                    }
                    i = overlap;
                    while i < extrapolation_len {
                        self.decode_mem[ch_off + decode_buffer_size - n + i as usize] *= ratio;
                        i += 1;
                    }
                }
                c += 1;
                if c >= channels {
                    break;
                }
            }
            #[cfg(feature = "deep-plc")]
            if curr_neural && let Some(lpcnet) = lpcnet {
                use crate::dnn::spectrum::{FRAME_SIZE, PREEMPHASIS};

                let base = decode_buffer_size - n;
                // The periodic concealment's first `overlap` samples, kept for the cross-fade.
                let mut buf_copy = [0f32; 2 * 240];
                for c in 0..channels as usize {
                    let start = c * chan_stride + base;
                    buf_copy[c * overlap_u..(c + 1) * overlap_u]
                        .copy_from_slice(&self.decode_mem[start..start + overlap_u]);
                }
                // The PLC covers the frame, the resampling delay and the overlap at the end.
                let samples_needed16k = (n + SINC_ORDER + overlap_u) / 3;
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
                for i in 0..(n + overlap_u) / 3 {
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
                for sample in &mut buf[decode_buffer_size..decode_buffer_size + overlap_u] {
                    let tmp = *sample;
                    *sample -= PREEMPHASIS * overlap_mem;
                    overlap_mem = tmp;
                }
                // The neural PLC is mono, so both channels get its output.
                if channels == 2 {
                    self.decode_mem
                        .copy_within(..decode_buffer_size + overlap_u, chan_stride);
                }
                // The first neural frame fades in from the periodic concealment over 2.5 ms.
                if !last_neural {
                    for c in 0..channels as usize {
                        let start = c * chan_stride + base;
                        for i in 0..overlap_u {
                            self.decode_mem[start + i] = (1.0 - window[i])
                                * buf_copy[c * overlap_u + i]
                                + window[i] * self.decode_mem[start + i];
                        }
                    }
                }
            }
            self.prefilter_and_fold = 1;
        }
        self.loss_duration = 10000_i32.min(loss_duration + (1 << lm));
        self.plc_duration = 10000_i32.min(self.plc_duration + (1 << lm));
        #[cfg(feature = "dred")]
        if curr_frame_type == FRAME_DRED {
            self.plc_duration = 0;
            self.skip_plc = 0;
        }
        self.last_frame_type = curr_frame_type;
    }
}

/// Feeds the last 40 ms of decoded audio, resampled to 16 kHz, to the neural PLC.
///
/// Upstream C: celt/celt_decoder.c:update_plc_state
#[cfg(feature = "deep-plc")]
fn update_plc_state(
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
    let fec_read_pos = lpcnet.fec_read_pos;
    let fec_skip = lpcnet.fec_skip;
    for frame in buf16k.chunks_exact(FRAME_SIZE) {
        lpcnet.update(frame);
    }
    lpcnet.fec_read_pos = fec_read_pos;
    lpcnet.fec_skip = fec_skip;
}
