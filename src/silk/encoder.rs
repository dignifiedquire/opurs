//! The SILK encoder.
// Upstream C: `silk/enc_API.c`
// Upstream C: `silk/check_control_input.c`

use bytemuck::{Zeroable, write_zeroes};

use crate::{
    arch::Arch,
    celt::{float_cast::float2int16, range_coder::RangeCoder},
    enums::{Channels, RateControl},
    silk::{
        constants::{ENCODER_NUM_CHANNELS, MAX_API_FS_KHZ, MAX_FRAME_LENGTH_MS},
        errors::SilkError,
        fixed_point::{fix_const, smlawb},
        float::encoder_state::{EncoderState, ShapeState},
        indices::{CodingMode, FrameCopy, LBRR_FLAGS_ICDF_PTR, SignalType},
        pulses::encode_pulses,
        stereo::{StereoEncoderState, encode_pred},
        tuning_parameters::{
            BITRESERVOIR_DECAY_TIME_MS, MAX_BANDWIDTH_SWITCH_DELAY_MS, SPEECH_ACTIVITY_DTX_THRES,
        },
        vad::OpusActivity,
        variable_cutoff::{LowPassState, hp_variable_cutoff},
    },
};

/// Whether `Encoder::encode` only prefills buffers, without coding.
///
/// If it does, the input must contain 10 ms of audio, irrespective of what
/// [`EncoderControl::payload_size_ms`] is set to.
// Upstream C: silk/enc_API.c:silk_Encode
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Prefill {
    Off,
    On,
    /// Also saves the low-pass filter, so bandwidth switching can keep handling transitions.
    KeepLowPass,
}

/// `C` is an array with the state of one channel for mono input, or of two channels for stereo.
// Upstream C: silk/float/structs_FLP.h:silk_encoder
#[derive(Copy, Clone, Debug, Zeroable)]
#[repr(C)]
pub struct Encoder<C = [EncoderState]>
where
    C: ?Sized,
{
    pub stereo: StereoEncoderState,
    pub n_bits_used_lbrr: i32,
    pub n_bits_exceeded: i32,
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub n_prev_channels_internal: usize,
    pub time_since_switch_allowed_ms: i32,
    pub allow_bandwidth_switch: bool,
    pub prev_decode_only_middle: bool,
    // The last field can have a length that is known only at run time.
    pub channel_state: C,
}

impl Encoder {
    // Upstream C: silk/enc_API.c:silk_InitEncoder
    pub(crate) fn reset(&mut self, arch: Arch, enc_status: &mut EncoderControl) {
        let Self {
            stereo,
            n_bits_used_lbrr,
            n_bits_exceeded,
            n_channels_api,
            n_channels_internal,
            n_prev_channels_internal,
            time_since_switch_allowed_ms,
            allow_bandwidth_switch,
            prev_decode_only_middle,
            channel_state,
        } = self;
        write_zeroes(stereo);
        *n_bits_used_lbrr = 0;
        *n_bits_exceeded = 0;
        *n_channels_api = 1;
        *n_channels_internal = 1;
        *n_prev_channels_internal = 0;
        *time_since_switch_allowed_ms = 0;
        *allow_bandwidth_switch = false;
        *prev_decode_only_middle = false;
        for state in channel_state {
            state.reset(arch);
        }
        self.fill_control(enc_status);
    }

    // Upstream C: silk/enc_API.c:silk_QueryEncoder
    fn fill_control(&self, enc_status: &mut EncoderControl) {
        let state = &self.channel_state[0];
        enc_status.n_channels_api = self.n_channels_api;
        enc_status.n_channels_internal = self.n_channels_internal;
        enc_status.api_sample_rate = state.common.api_fs_hz;
        enc_status.max_internal_sample_rate = state.common.max_internal_fs_hz;
        enc_status.min_internal_sample_rate = state.common.min_internal_fs_hz;
        enc_status.desired_internal_sample_rate = state.common.desired_internal_fs_hz;
        enc_status.payload_size_ms = state.common.packet_size_ms;
        enc_status.bit_rate = state.common.target_rate_bps;
        enc_status.packet_loss_percentage = state.common.packet_loss_perc;
        enc_status.complexity = state.common.complexity;
        enc_status.use_in_band_fec = state.common.use_in_band_fec;
        enc_status.use_dtx = state.common.use_dtx;
        enc_status.use_cbr = state.common.use_cbr;
        enc_status.internal_sample_rate = state.common.fs_khz as u32 * 1000;
        enc_status.allow_bandwidth_switch = state.common.allow_bandwidth_switch;
        enc_status.in_wb_mode_without_variable_lp =
            state.common.fs_khz == 16 && state.common.low_pass.mode == 0;
    }

    // Upstream C: silk/enc_API.c:silk_Encode
    pub(crate) fn encode(
        &mut self,
        enc_control: &mut EncoderControl,
        samples_in: &[f32],
        n_samples_in: usize,
        mut ps_range_enc: Option<&mut RangeCoder<'_>>,
        prefill: Prefill,
        activity: OpusActivity,
    ) -> Result<i32, SilkError> {
        let mut n_bytes_out = 0;
        let mut n_bits: i32;
        let mut flags: i32;
        let mut tmp_payload_size_ms = 0;
        let mut tmp_complexity = 0;
        let mut n_samples_to_buffer: usize;
        let mut n_samples_from_input: usize;
        let mut target_rate_bps: i32;
        let mut mstarget_rates_bps: [i32; 2] = [0; 2];
        let mut channel_rate_bps: i32;
        let mut lbrr_symbol: i32;
        let mut samples_in_off: usize = 0;
        let mut n_samples_in = n_samples_in;

        debug_assert_eq!(ps_range_enc.is_none(), prefill != Prefill::Off);
        debug_assert!(
            enc_control.n_channels_api >= enc_control.n_channels_internal
                && enc_control.n_channels_api >= self.n_channels_internal
        );
        if enc_control.reduced_dependency {
            for n in 0..enc_control.n_channels_api {
                self.channel_state[n].common.first_frame_after_reset = true;
            }
        }
        for n in 0..enc_control.n_channels_api {
            self.channel_state[n].common.n_frames_encoded = 0;
        }
        enc_control.validate()?;
        enc_control.switch_ready = false;
        if enc_control.n_channels_internal > self.n_channels_internal {
            let arch = self.channel_state[0].common.arch;
            self.channel_state[1].reset(arch);
            self.stereo.pred_prev_q13 = [0; 2];
            self.stereo.s_side = [0; 2];
            self.stereo.mid_side_amp_q0[0] = 0;
            self.stereo.mid_side_amp_q0[1] = 1;
            self.stereo.mid_side_amp_q0[2] = 0;
            self.stereo.mid_side_amp_q0[3] = 1;
            self.stereo.width_prev_q14 = 0;
            self.stereo.smth_width_q14 = fix_const!(1.0, 14) as i16;
            if self.n_channels_api == 2 {
                self.channel_state[1].common.resampler_state =
                    self.channel_state[0].common.resampler_state;
                self.channel_state[1].common.in_hp_state = self.channel_state[0].common.in_hp_state;
            }
        }
        let transition = enc_control.payload_size_ms != self.channel_state[0].common.packet_size_ms
            || self.n_channels_internal != enc_control.n_channels_internal;
        self.n_channels_api = enc_control.n_channels_api;
        self.n_channels_internal = enc_control.n_channels_internal;
        let api_sample_rate = enc_control.api_sample_rate as usize;
        let n_blocks_of_10ms = 100 * n_samples_in / api_sample_rate;
        let tot_blocks = if n_blocks_of_10ms > 1 {
            n_blocks_of_10ms >> 1
        } else {
            1
        };
        let mut curr_block = 0;
        if prefill != Prefill::Off {
            let mut save_lp = LowPassState {
                in_lp_state: [0; 2],
                transition_frame_no: 0,
                mode: 0,
                saved_fs_khz: 0,
            };
            if n_blocks_of_10ms != 1 {
                return Err(SilkError::SampleCount);
            }
            if prefill == Prefill::KeepLowPass {
                save_lp = self.channel_state[0].common.low_pass;
                // The reset clears the rate, but the transition needs it to continue.
                save_lp.saved_fs_khz = self.channel_state[0].common.fs_khz;
            }
            for n in 0..enc_control.n_channels_internal {
                let arch = self.channel_state[n].common.arch;
                self.channel_state[n].reset(arch);
                if prefill == Prefill::KeepLowPass {
                    self.channel_state[n].common.low_pass = save_lp;
                }
            }
            tmp_payload_size_ms = enc_control.payload_size_ms;
            enc_control.payload_size_ms = 10;
            tmp_complexity = enc_control.complexity;
            enc_control.complexity = 0;
            for n in 0..enc_control.n_channels_internal {
                self.channel_state[n].common.controlled_since_last_payload = false;
                self.channel_state[n].common.prefill_flag = true;
            }
        } else {
            if n_blocks_of_10ms * api_sample_rate != 100 * n_samples_in {
                return Err(SilkError::SampleCount);
            }
            if 1000 * n_samples_in > enc_control.payload_size_ms as usize * api_sample_rate {
                return Err(SilkError::SampleCount);
            }
        }
        for n in 0..enc_control.n_channels_internal {
            let force_fs_khz = if n == 1 {
                self.channel_state[0].common.fs_khz
            } else {
                0
            };
            self.channel_state[n].common.allow_bandwidth_switch = self.allow_bandwidth_switch;
            self.channel_state[n].apply_control(enc_control, n, force_fs_khz)?;
            if self.channel_state[n].common.first_frame_after_reset || transition {
                for _i in 0..self.channel_state[0].common.n_frames_per_packet {
                    self.channel_state[n].common.lbrr_flags[_i] = false;
                }
            }
            self.channel_state[n].common.in_dtx = self.channel_state[n].common.use_dtx;
        }
        debug_assert!(
            enc_control.n_channels_internal == 1
                || self.channel_state[0].common.fs_khz == self.channel_state[1].common.fs_khz
        );
        let n_samples_to_buffer_max = 10 * n_blocks_of_10ms * self.channel_state[0].common.fs_khz;
        // Every pass of the loop reads at most one frame from the input.
        let mut buf = [0i16; MAX_FRAME_LENGTH_MS * MAX_API_FS_KHZ];
        loop {
            let mut curr_n_bits_used_lbrr: i32 = 0;
            n_samples_to_buffer = self.channel_state[0].common.frame_length
                - self.channel_state[0].common.input_buf_ix;
            n_samples_to_buffer = n_samples_to_buffer.min(n_samples_to_buffer_max);
            n_samples_from_input = n_samples_to_buffer
                * self.channel_state[0].common.api_fs_hz as usize
                / (self.channel_state[0].common.fs_khz * 1000);
            if enc_control.n_channels_api == 2 && enc_control.n_channels_internal == 2 {
                let id = self.channel_state[0].common.n_frames_encoded;
                // De-interleave left channel
                for k in 0..n_samples_from_input {
                    buf[k] = float2int16(samples_in[samples_in_off + 2 * k]);
                }
                // Making sure to start both resamplers from the same state when switching from mono to stereo
                if self.n_prev_channels_internal == 1 && id == 0 {
                    self.channel_state[1].common.resampler_state =
                        self.channel_state[0].common.resampler_state;
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix;
                    let s0 = &mut self.channel_state[0];
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer],
                        &buf[..n_samples_from_input],
                        s0.common.arch,
                    );
                }
                self.channel_state[0].common.input_buf_ix += n_samples_to_buffer;

                n_samples_to_buffer = self.channel_state[1].common.frame_length
                    - self.channel_state[1].common.input_buf_ix;
                n_samples_to_buffer = n_samples_to_buffer
                    .min(10 * n_blocks_of_10ms * self.channel_state[1].common.fs_khz);
                // De-interleave right channel
                for k in 0..n_samples_from_input {
                    buf[k] = float2int16(samples_in[samples_in_off + 2 * k + 1]);
                }
                {
                    let ix1 = self.channel_state[1].common.input_buf_ix;
                    let s1 = &mut self.channel_state[1];
                    s1.common.resampler_state.resample(
                        &mut s1.common.input_buf[ix1 + 2..ix1 + 2 + n_samples_to_buffer],
                        &buf[..n_samples_from_input],
                        s1.common.arch,
                    );
                }
                self.channel_state[1].common.input_buf_ix += n_samples_to_buffer;
            } else if enc_control.n_channels_api == 2 && enc_control.n_channels_internal == 1 {
                // Downmix stereo to mono
                for k in 0..n_samples_from_input {
                    let sum = i32::from(float2int16(samples_in[samples_in_off + 2 * k]))
                        + i32::from(float2int16(samples_in[samples_in_off + 2 * k + 1]));
                    buf[k] = ((sum >> 1) + (sum & 1)) as i16;
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix;
                    let s0 = &mut self.channel_state[0];
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer],
                        &buf[..n_samples_from_input],
                        s0.common.arch,
                    );
                }
                // On the first mono frame, average the results for the two resampler states, unless
                // the internal rate just changed and the second one still runs at the old rate.
                if self.n_prev_channels_internal == 2
                    && self.channel_state[0].common.n_frames_encoded == 0
                    && self.channel_state[1].common.fs_khz == self.channel_state[0].common.fs_khz
                {
                    {
                        let ix1 = self.channel_state[1].common.input_buf_ix;
                        let s1 = &mut self.channel_state[1];
                        s1.common.resampler_state.resample(
                            &mut s1.common.input_buf[ix1 + 2..],
                            &buf[..n_samples_from_input],
                            s1.common.arch,
                        );
                    }
                    let frame_len = self.channel_state[0].common.frame_length;
                    let ix0 = self.channel_state[0].common.input_buf_ix;
                    let ix1 = self.channel_state[1].common.input_buf_ix;
                    for k in 0..frame_len {
                        let idx0 = ix0 + k + 2;
                        let idx1 = ix1 + k + 2;
                        self.channel_state[0].common.input_buf[idx0] =
                            ((i32::from(self.channel_state[0].common.input_buf[idx0])
                                + i32::from(self.channel_state[1].common.input_buf[idx1]))
                                >> 1) as i16;
                    }
                }
                self.channel_state[0].common.input_buf_ix += n_samples_to_buffer;
            } else {
                debug_assert!(
                    enc_control.n_channels_api == 1 && enc_control.n_channels_internal == 1
                );
                for k in 0..n_samples_from_input {
                    buf[k] = float2int16(samples_in[samples_in_off + k]);
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix;
                    let s0 = &mut self.channel_state[0];
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer],
                        &buf[..n_samples_from_input],
                        s0.common.arch,
                    );
                }
                self.channel_state[0].common.input_buf_ix += n_samples_to_buffer;
            }
            samples_in_off += n_samples_from_input * enc_control.n_channels_api;
            n_samples_in -= n_samples_from_input;
            self.allow_bandwidth_switch = false;
            if self.channel_state[0].common.input_buf_ix < self.channel_state[0].common.frame_length
            {
                break;
            }
            debug_assert_eq!(
                self.channel_state[0].common.input_buf_ix,
                self.channel_state[0].common.frame_length
            );
            debug_assert!(
                enc_control.n_channels_internal == 1
                    || self.channel_state[1].common.input_buf_ix
                        == self.channel_state[1].common.frame_length
            );
            if self.channel_state[0].common.n_frames_encoded == 0
                && let Some(ps_range_enc) = ps_range_enc.as_deref_mut()
            {
                let mut icdf: [u8; 2] = [0, 0];
                icdf[0] = (256
                    - (256
                        >> ((self.channel_state[0].common.n_frames_per_packet + 1)
                            * enc_control.n_channels_internal))) as u8;
                ps_range_enc.encode_icdf(0, &icdf, 8);
                curr_n_bits_used_lbrr = ps_range_enc.tell();
                for n in 0..enc_control.n_channels_internal {
                    lbrr_symbol = 0;
                    for _i in 0..self.channel_state[n].common.n_frames_per_packet {
                        lbrr_symbol |= i32::from(self.channel_state[n].common.lbrr_flags[_i]) << _i;
                    }
                    self.channel_state[n].common.lbrr_flag = lbrr_symbol > 0;
                    if lbrr_symbol != 0 && self.channel_state[n].common.n_frames_per_packet > 1 {
                        ps_range_enc.encode_icdf(
                            lbrr_symbol - 1,
                            LBRR_FLAGS_ICDF_PTR
                                [self.channel_state[n].common.n_frames_per_packet - 2],
                            8,
                        );
                    }
                }
                for _i in 0..self.channel_state[0].common.n_frames_per_packet {
                    for n in 0..enc_control.n_channels_internal {
                        if self.channel_state[n].common.lbrr_flags[_i] {
                            if enc_control.n_channels_internal == 2 && n == 0 {
                                encode_pred(ps_range_enc, &self.stereo.pred_ix[_i]);
                                // Otherwise the LBRR flag of the side channel tells the decoder
                                // that the side is coded.
                                if !self.channel_state[1].common.lbrr_flags[_i] {
                                    self.stereo.encode_mid_only(ps_range_enc, _i);
                                }
                            }
                            let cond_coding =
                                if _i > 0 && self.channel_state[n].common.lbrr_flags[_i - 1] {
                                    CodingMode::Conditionally
                                } else {
                                    CodingMode::Independently
                                };
                            self.channel_state[n].common.encode_indices(
                                ps_range_enc,
                                _i,
                                FrameCopy::Lbrr,
                                cond_coding,
                            );
                            encode_pulses(
                                ps_range_enc,
                                self.channel_state[n].common.indices_lbrr[_i].signal_type,
                                self.channel_state[n].common.indices_lbrr[_i].quant_offset_type,
                                &mut self.channel_state[n].common.pulses_lbrr[_i],
                                self.channel_state[n].common.frame_length,
                            );
                        }
                    }
                }
                for n in 0..enc_control.n_channels_internal {
                    self.channel_state[n].common.lbrr_flags = [false; 3];
                }
                curr_n_bits_used_lbrr = ps_range_enc.tell() - curr_n_bits_used_lbrr;
            }
            hp_variable_cutoff(&mut self.channel_state);
            n_bits = enc_control.bit_rate * enc_control.payload_size_ms as i32 / 1000;
            if prefill == Prefill::Off {
                // self.n_bits_used_lbrr is an exponential moving average of the LBRR usage,
                // except that for the first LBRR frame it does no averaging and for the first
                // frame after LBRR, it goes back to zero immediately.
                if curr_n_bits_used_lbrr < 10 {
                    self.n_bits_used_lbrr = 0;
                } else if self.n_bits_used_lbrr < 10 {
                    self.n_bits_used_lbrr = curr_n_bits_used_lbrr;
                } else {
                    self.n_bits_used_lbrr = (self.n_bits_used_lbrr + curr_n_bits_used_lbrr) / 2;
                }
                n_bits -= self.n_bits_used_lbrr;
            }
            n_bits /= self.channel_state[0].common.n_frames_per_packet as i32;
            if enc_control.payload_size_ms == 10 {
                target_rate_bps = i32::from(n_bits as i16) * 100;
            } else {
                target_rate_bps = i32::from(n_bits as i16) * 50;
            }
            target_rate_bps -= self.n_bits_exceeded * 1000 / BITRESERVOIR_DECAY_TIME_MS;
            if self.channel_state[0].common.n_frames_encoded > 0
                && let Some(ps_range_enc) = ps_range_enc.as_deref()
            {
                let bits_balance = ps_range_enc.tell()
                    - self.n_bits_used_lbrr
                    - n_bits * self.channel_state[0].common.n_frames_encoded as i32;
                target_rate_bps -= bits_balance * 1000 / BITRESERVOIR_DECAY_TIME_MS;
            }
            target_rate_bps = if enc_control.bit_rate > 5000 {
                target_rate_bps.clamp(5000, enc_control.bit_rate)
            } else {
                target_rate_bps.clamp(enc_control.bit_rate, 5000)
            };
            if enc_control.n_channels_internal == 2 {
                if let [s0, s1] = &mut self.channel_state {
                    let frame_length = s0.common.frame_length;
                    let nfe = s0.common.n_frames_encoded;
                    let speech_activity = s0.common.speech_activity_q8;
                    let fs_khz = s0.common.fs_khz;
                    let next_channels = if enc_control.to_mono {
                        Channels::Mono
                    } else {
                        Channels::Stereo
                    };
                    let x1 = &mut s0.common.input_buf[..frame_length + 2];
                    let x2 = &mut s1.common.input_buf[..frame_length + 2];
                    self.stereo.convert_to_mid_side(
                        x1,
                        x2,
                        nfe,
                        &mut mstarget_rates_bps,
                        target_rate_bps,
                        speech_activity,
                        next_channels,
                        fs_khz,
                        frame_length,
                    );
                }
                if !self.stereo.mid_only_flags[self.channel_state[0].common.n_frames_encoded] {
                    if self.prev_decode_only_middle {
                        self.channel_state[1].shape = ShapeState::default();
                        write_zeroes(&mut self.channel_state[1].common.nsq);
                        self.channel_state[1].common.prev_nlsfq_q15 = [0; 16];
                        self.channel_state[1].common.low_pass.in_lp_state = [0; 2];
                        self.channel_state[1].common.prev_lag = 100;
                        self.channel_state[1].common.nsq.lag_prev = 100;
                        self.channel_state[1].shape.last_gain_index = 10;
                        self.channel_state[1].common.prev_signal_type = SignalType::NoVoiceActivity;
                        self.channel_state[1].common.nsq.prev_gain_q16 = 65536;
                        self.channel_state[1].common.first_frame_after_reset = true;
                    }
                    self.channel_state[1].detect_voice_activity(activity);
                } else {
                    self.channel_state[1].common.vad_flags
                        [self.channel_state[0].common.n_frames_encoded] = false;
                }
                if let Some(ps_range_enc) = ps_range_enc.as_deref_mut() {
                    let nfe = self.channel_state[0].common.n_frames_encoded;
                    encode_pred(ps_range_enc, &self.stereo.pred_ix[nfe]);
                    if !self.channel_state[1].common.vad_flags[nfe] {
                        self.stereo.encode_mid_only(ps_range_enc, nfe);
                    }
                }
            } else {
                let frame_length = self.channel_state[0].common.frame_length;
                self.channel_state[0].common.input_buf[..2].copy_from_slice(&self.stereo.s_mid);
                self.stereo.s_mid.copy_from_slice(
                    &self.channel_state[0].common.input_buf[frame_length..frame_length + 2],
                );
            }
            self.channel_state[0].detect_voice_activity(activity);
            for n in 0..enc_control.n_channels_internal {
                let mut max_bits: i32;
                let mut rate_control: RateControl;
                max_bits = enc_control.max_bits;
                if tot_blocks == 2 && curr_block == 0 {
                    max_bits = max_bits * 3 / 5;
                } else if tot_blocks == 3 {
                    if curr_block == 0 {
                        max_bits = max_bits * 2 / 5;
                    } else if curr_block == 1 {
                        max_bits = max_bits * 3 / 4;
                    }
                }
                rate_control = if enc_control.use_cbr && curr_block == tot_blocks - 1 {
                    RateControl::Cbr
                } else {
                    RateControl::Vbr
                };
                if enc_control.n_channels_internal == 1 {
                    channel_rate_bps = target_rate_bps;
                } else {
                    channel_rate_bps = mstarget_rates_bps[n];
                    if n == 0 && mstarget_rates_bps[1] > 0 {
                        rate_control = RateControl::Vbr;
                        max_bits -= enc_control.max_bits / (tot_blocks * 2) as i32;
                    }
                }
                if channel_rate_bps > 0 {
                    self.channel_state[n].common.control_snr(channel_rate_bps);
                    let cond_coding_0: CodingMode =
                        if self.channel_state[0].common.n_frames_encoded <= n {
                            CodingMode::Independently
                        } else if n > 0 && self.prev_decode_only_middle {
                            // The previous frame of this packet had no side channel. Encoder and
                            // decoder both reset its state, so LTP needs no scaling.
                            CodingMode::IndependentlyNoLtpScaling
                        } else {
                            CodingMode::Conditionally
                        };
                    let ps_range_enc = ps_range_enc.as_deref_mut();
                    n_bytes_out = self.channel_state[n].encode_frame(
                        ps_range_enc,
                        cond_coding_0,
                        max_bits,
                        rate_control,
                    );
                }
                self.channel_state[n].common.controlled_since_last_payload = false;
                self.channel_state[n].common.input_buf_ix = 0;
                self.channel_state[n].common.n_frames_encoded += 1;
            }
            self.prev_decode_only_middle =
                self.stereo.mid_only_flags[self.channel_state[0].common.n_frames_encoded - 1];
            if n_bytes_out > 0
                && self.channel_state[0].common.n_frames_encoded
                    == self.channel_state[0].common.n_frames_per_packet
            {
                flags = 0;
                for n in 0..enc_control.n_channels_internal {
                    for _i in 0..self.channel_state[n].common.n_frames_per_packet {
                        flags <<= 1;
                        flags |= i32::from(self.channel_state[n].common.vad_flags[_i]);
                    }
                    flags <<= 1;
                    flags |= i32::from(self.channel_state[n].common.lbrr_flag);
                }
                if let Some(ps_range_enc) = ps_range_enc.as_deref_mut() {
                    ps_range_enc.patch_initial_bits(
                        flags as u32,
                        ((self.channel_state[0].common.n_frames_per_packet + 1)
                            * enc_control.n_channels_internal) as u32,
                    );
                }
                if self.channel_state[0].common.in_dtx
                    && (enc_control.n_channels_internal == 1 || self.channel_state[1].common.in_dtx)
                {
                    n_bytes_out = 0;
                }
                self.n_bits_exceeded += n_bytes_out * 8;
                self.n_bits_exceeded -=
                    enc_control.bit_rate * enc_control.payload_size_ms as i32 / 1000;
                self.n_bits_exceeded = self.n_bits_exceeded.clamp(0, 10000);
                let speech_act_thr_for_switch_q8 = smlawb(
                    fix_const!(f64::from(SPEECH_ACTIVITY_DTX_THRES), 8),
                    fix_const!(
                        f64::from(
                            (1.0 - SPEECH_ACTIVITY_DTX_THRES) / MAX_BANDWIDTH_SWITCH_DELAY_MS
                        ),
                        16 + 8
                    ),
                    self.time_since_switch_allowed_ms,
                );
                if self.channel_state[0].common.speech_activity_q8 < speech_act_thr_for_switch_q8 {
                    self.allow_bandwidth_switch = true;
                    self.time_since_switch_allowed_ms = 0;
                } else {
                    self.allow_bandwidth_switch = false;
                    self.time_since_switch_allowed_ms += enc_control.payload_size_ms as i32;
                }
            }
            if n_samples_in == 0 {
                break;
            }
            curr_block += 1;
        }
        self.n_prev_channels_internal = enc_control.n_channels_internal;
        enc_control.allow_bandwidth_switch = self.allow_bandwidth_switch;
        enc_control.in_wb_mode_without_variable_lp = self.channel_state[0].common.fs_khz == 16
            && self.channel_state[0].common.low_pass.mode == 0;
        enc_control.internal_sample_rate = self.channel_state[0].common.fs_khz as u32 * 1000;
        enc_control.stereo_width_q14 = if enc_control.to_mono {
            0
        } else {
            i32::from(self.stereo.smth_width_q14)
        };
        if prefill != Prefill::Off {
            enc_control.payload_size_ms = tmp_payload_size_ms;
            enc_control.complexity = tmp_complexity;
            for n in 0..enc_control.n_channels_internal {
                self.channel_state[n].common.controlled_since_last_payload = false;
                self.channel_state[n].common.prefill_flag = false;
            }
        }
        enc_control.signal_type = self.channel_state[0].common.indices.signal_type;
        enc_control.offset = self.channel_state[0].common.indices.quant_offset_q10();
        Ok(n_bytes_out)
    }
}

/// Controls encoder operation.
///
/// The fields from `internal_sample_rate` on are outputs of `Encoder::encode`.
/// Sample rates are in Hz. The internal ones are 8000, 12000 or 16000.
// Upstream C: silk/control.h:silk_EncControlStruct
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub struct EncoderControl {
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    /// Input signal sampling rate: 8000, 12000, 16000, 24000 or 48000, and 96000 with `qext`.
    ///
    /// The check of the settings also accepts 32000 and 44100, but the
    /// resampler rejects them, with an error or a failed debug assertion.
    pub api_sample_rate: u32,
    pub max_internal_sample_rate: u32,
    pub min_internal_sample_rate: u32,
    /// Soft request for the internal sampling rate.
    ///
    /// Waits for [`Self::opus_can_switch`] while the current rate is within the
    /// two limits.
    pub desired_internal_sample_rate: u32,
    /// Duration of the Opus frame in milliseconds: 10, 20, 40 or 60.
    pub payload_size_ms: u32,
    /// Bitrate during active speech in bits per second, for all channels together.
    pub bit_rate: i32,
    pub packet_loss_percentage: u8,
    /// Complexity mode. 0 is lowest, 10 is highest complexity.
    pub complexity: u8,
    pub use_in_band_fec: bool,
    pub use_dred: bool,
    /// Whether to code the frames of this packet again, as in-band FEC in the next packet.
    pub lbrr_coded: bool,
    pub use_dtx: bool,
    pub use_cbr: bool,
    /// Maximum number of bits allowed for the Opus frame.
    ///
    /// The encoder lowers it when a bandwidth switch is pending.
    pub max_bits: i32,
    /// Causes a smooth downmix to mono, so that the next packet can be mono.
    pub to_mono: bool,
    /// Whether the Opus encoder is allowing the bandwidth switch [`Self::switch_ready`] announces.
    pub opus_can_switch: bool,
    /// Makes frames as independent as possible, but still uses LPC.
    ///
    /// Codes the first frame of every packet like the first one after a reset.
    pub reduced_dependency: bool,
    pub internal_sample_rate: u32,
    /// Whether bandwidth switching is allowed, because of low voice activity.
    pub allow_bandwidth_switch: bool,
    /// Whether SILK runs in WB mode without variable LP filter.
    ///
    /// Used for switching between WB, SWB and FB. The encoder sets it at an
    /// internal sampling rate of 16 kHz with `low_pass.mode == 0`.
    pub in_wb_mode_without_variable_lp: bool,
    pub stereo_width_q14: i32,
    /// Tells the Opus encoder that SILK is ready to switch, once [`Self::opus_can_switch`] is set.
    pub switch_ready: bool,
    pub signal_type: SignalType,
    /// SILK offset (dithering) in Q10.
    pub offset: i32,
}

impl EncoderControl {
    // Upstream C: silk/check_control_input.c:check_control_input
    fn validate(&self) -> Result<(), SilkError> {
        if !api_sample_rate_supported(self.api_sample_rate)
            || self.desired_internal_sample_rate != 8000
                && self.desired_internal_sample_rate != 12000
                && self.desired_internal_sample_rate != 16000
            || self.max_internal_sample_rate != 8000
                && self.max_internal_sample_rate != 12000
                && self.max_internal_sample_rate != 16000
            || self.min_internal_sample_rate != 8000
                && self.min_internal_sample_rate != 12000
                && self.min_internal_sample_rate != 16000
            || self.min_internal_sample_rate > self.desired_internal_sample_rate
            || self.max_internal_sample_rate < self.desired_internal_sample_rate
            || self.min_internal_sample_rate > self.max_internal_sample_rate
        {
            return Err(SilkError::SampleRate);
        }
        if self.payload_size_ms != 10
            && self.payload_size_ms != 20
            && self.payload_size_ms != 40
            && self.payload_size_ms != 60
        {
            return Err(SilkError::PacketDuration);
        }
        if self.packet_loss_percentage > 100 {
            return Err(SilkError::PacketLoss);
        }
        if self.n_channels_api < 1 || self.n_channels_api > ENCODER_NUM_CHANNELS {
            return Err(SilkError::ChannelCount);
        }
        if self.n_channels_internal < 1 || self.n_channels_internal > ENCODER_NUM_CHANNELS {
            return Err(SilkError::ChannelCount);
        }
        if self.n_channels_internal > self.n_channels_api {
            return Err(SilkError::ChannelCount);
        }
        if self.complexity > 10 {
            return Err(SilkError::Complexity);
        }
        Ok(())
    }
}

// Upstream C: silk/check_control_input.c:check_control_input
#[inline]
fn api_sample_rate_supported(api_sample_rate: u32) -> bool {
    matches!(
        api_sample_rate,
        8000 | 12000 | 16000 | 24000 | 32000 | 44100 | 48000
    ) || {
        #[cfg(feature = "qext")]
        {
            api_sample_rate == 96000
        }
        #[cfg(not(feature = "qext"))]
        {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_control() -> EncoderControl {
        EncoderControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 48_000,
            max_internal_sample_rate: 16_000,
            min_internal_sample_rate: 8_000,
            desired_internal_sample_rate: 16_000,
            payload_size_ms: 20,
            bit_rate: 24_000,
            packet_loss_percentage: 0,
            complexity: 10,
            use_in_band_fec: false,
            use_dred: false,
            lbrr_coded: false,
            use_dtx: false,
            use_cbr: false,
            max_bits: 0,
            to_mono: false,
            opus_can_switch: false,
            reduced_dependency: false,
            internal_sample_rate: 0,
            allow_bandwidth_switch: false,
            in_wb_mode_without_variable_lp: false,
            stereo_width_q14: 0,
            switch_ready: false,
            signal_type: SignalType::NoVoiceActivity,
            offset: 0,
        }
    }

    #[test]
    fn valid_control_returns_no_error() {
        let ctrl = baseline_control();
        assert_eq!(ctrl.validate(), Ok(()));
    }

    #[test]
    fn invalid_payload_size_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.payload_size_ms = 15;
        assert_eq!(ctrl.validate(), Err(SilkError::PacketDuration));
    }

    #[test]
    fn invalid_loss_rate_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.packet_loss_percentage = 101;
        assert_eq!(ctrl.validate(), Err(SilkError::PacketLoss));
    }

    #[test]
    fn invalid_complexity_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.complexity = 11;
        assert_eq!(ctrl.validate(), Err(SilkError::Complexity));
    }

    #[test]
    fn invalid_channel_relationship_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.n_channels_api = 1;
        ctrl.n_channels_internal = 2;
        assert_eq!(ctrl.validate(), Err(SilkError::ChannelCount));
    }

    #[test]
    #[cfg(not(feature = "qext"))]
    fn non_qext_rejects_96k_api_rate() {
        let mut ctrl = baseline_control();
        ctrl.api_sample_rate = 96_000;
        assert_eq!(ctrl.validate(), Err(SilkError::SampleRate));
    }

    #[test]
    #[cfg(feature = "qext")]
    fn qext_accepts_96k_api_rate() {
        let mut ctrl = baseline_control();
        ctrl.api_sample_rate = 96_000;
        assert_eq!(ctrl.validate(), Ok(()));
    }
}
