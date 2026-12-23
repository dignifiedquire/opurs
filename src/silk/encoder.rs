//! The SILK encoder.
//!
//! Upstream C: `silk/enc_API.c`
//! Upstream C: `silk/check_control_input.c`

pub(crate) use crate::silk::errors::{
    ENC_FS_NOT_SUPPORTED, ENC_INVALID_CBR_SETTING, ENC_INVALID_COMPLEXITY_SETTING,
    ENC_INVALID_DTX_SETTING, ENC_INVALID_INBAND_FEC_SETTING, ENC_INVALID_LOSS_RATE,
    ENC_INVALID_NUMBER_OF_CHANNELS_ERROR, ENC_PACKET_SIZE_NOT_SUPPORTED, NO_ERROR,
};
use crate::{
    arch::Arch,
    celt::{
        entcode::ec_tell,
        entenc::{EcEnc, ec_enc_icdf, ec_enc_patch_initial_bits},
        float_cast::float2int16,
    },
    silk::{
        constants::{
            CODE_CONDITIONALLY, CODE_INDEPENDENTLY, CODE_INDEPENDENTLY_NO_LTP_SCALING,
            ENCODER_NUM_CHANNELS, MAX_API_FS_KHZ, MAX_FRAME_LENGTH_MS, TYPE_NO_VOICE_ACTIVITY,
        },
        errors::ENC_INPUT_INVALID_NO_OF_SAMPLES,
        float::encoder_state::{EncoderState, ShapeState},
        indices::{LBRR_FLAGS_ICDF_PTR, QUANTIZATION_OFFSETS_Q10},
        nsq::NsqState,
        pulses::encode_pulses,
        stereo::{StereoEncoderState, encode_mid_only, encode_pred},
        tuning_parameters::{
            BITRESERVOIR_DECAY_TIME_MS, MAX_BANDWIDTH_SWITCH_DELAY_MS, SPEECH_ACTIVITY_DTX_THRES,
        },
        variable_cutoff::{LowPassState, hp_variable_cutoff},
    },
};

/// Upstream C: silk/float/structs_FLP.h:silk_encoder
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(crate) struct Encoder {
    pub channel_state: [EncoderState; 2],
    pub stereo: StereoEncoderState,
    pub n_bits_used_lbrr: i32,
    pub n_bits_exceeded: i32,
    pub n_channels_api: i32,
    pub n_channels_internal: i32,
    pub n_prev_channels_internal: i32,
    pub time_since_switch_allowed_ms: i32,
    pub allow_bandwidth_switch: i32,
    pub prev_decode_only_middle: i32,
}

impl Encoder {
    /// Upstream C: silk/enc_API.c:silk_InitEncoder
    pub(crate) fn reset(&mut self, arch: Arch, enc_status: &mut EncoderControl) {
        // Zero-init the encoder state
        *self = Self::default();
        for n in 0..ENCODER_NUM_CHANNELS as usize {
            self.channel_state[n].reset(arch);
        }
        self.n_channels_api = 1;
        self.n_channels_internal = 1;
        self.fill_control(enc_status);
    }

    /// Upstream C: silk/enc_API.c:silk_QueryEncoder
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
        enc_status.internal_sample_rate = i32::from(state.common.fs_khz as i16) * 1000;
        enc_status.allow_bandwidth_switch = state.common.allow_bandwidth_switch;
        enc_status.in_wb_mode_without_variable_lp =
            i32::from(state.common.fs_khz == 16 && state.common.low_pass.mode == 0);
    }

    /// Upstream C: silk/enc_API.c:silk_Encode
    pub(crate) fn encode(
        &mut self,
        enc_control: &mut EncoderControl,
        samples_in: &[f32],
        n_samples_in: i32,
        mut ps_range_enc: Option<&mut EcEnc<'_>>,
        n_bytes_out: &mut i32,
        prefill_flag: i32,
        activity: i32,
    ) -> i32 {
        let mut n: i32;
        let mut _i: i32;
        let mut n_bits: i32;
        let mut flags: i32;
        let mut tmp_payload_size_ms: i32 = 0;
        let mut tmp_complexity: i32 = 0;
        let mut ret: i32;
        let mut n_samples_to_buffer: i32;
        let mut n_samples_from_input: i32;
        let mut target_rate_bps: i32;
        let mut mstarget_rates_bps: [i32; 2] = [0; 2];
        let mut channel_rate_bps: i32;
        let mut lbrr_symbol: i32;
        let mut samples_in_off: usize = 0;
        let mut n_samples_in = n_samples_in;

        debug_assert_eq!(ps_range_enc.is_none(), prefill_flag != 0);
        debug_assert!(
            enc_control.n_channels_api >= enc_control.n_channels_internal
                && enc_control.n_channels_api >= self.n_channels_internal
        );
        if enc_control.reduced_dependency != 0 {
            n = 0;
            while n < enc_control.n_channels_api {
                self.channel_state[n as usize]
                    .common
                    .first_frame_after_reset = 1;
                n += 1;
            }
        }
        n = 0;
        while n < enc_control.n_channels_api {
            self.channel_state[n as usize].common.n_frames_encoded = 0;
            n += 1;
        }
        ret = enc_control.validate();
        if ret != 0 {
            return ret;
        }
        enc_control.switch_ready = 0;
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
            self.stereo.smth_width_q14 = (f64::from(1 << 14) + 0.5f64) as i32 as i16;
            if self.n_channels_api == 2 {
                self.channel_state[1].common.resampler_state =
                    self.channel_state[0].common.resampler_state;
                self.channel_state[1].common.in_hp_state = self.channel_state[0].common.in_hp_state;
            }
        }
        let transition = i32::from(
            enc_control.payload_size_ms != self.channel_state[0].common.packet_size_ms
                || self.n_channels_internal != enc_control.n_channels_internal,
        );
        self.n_channels_api = enc_control.n_channels_api;
        self.n_channels_internal = enc_control.n_channels_internal;
        let n_blocks_of_10ms = 100 * n_samples_in / enc_control.api_sample_rate;
        let tot_blocks = if n_blocks_of_10ms > 1 {
            n_blocks_of_10ms >> 1
        } else {
            1
        };
        let mut curr_block: i32 = 0;
        if prefill_flag != 0 {
            let mut save_lp = LowPassState {
                in_lp_state: [0; 2],
                transition_frame_no: 0,
                mode: 0,
                saved_fs_khz: 0,
            };
            if n_blocks_of_10ms != 1 {
                return ENC_INPUT_INVALID_NO_OF_SAMPLES;
            }
            if prefill_flag == 2 {
                save_lp = self.channel_state[0].common.low_pass;
                save_lp.saved_fs_khz = self.channel_state[0].common.fs_khz;
            }
            n = 0;
            while n < enc_control.n_channels_internal {
                let arch = self.channel_state[n as usize].common.arch;
                self.channel_state[n as usize].reset(arch);
                if prefill_flag == 2 {
                    self.channel_state[n as usize].common.low_pass = save_lp;
                }
                n += 1;
            }
            tmp_payload_size_ms = enc_control.payload_size_ms;
            enc_control.payload_size_ms = 10;
            tmp_complexity = enc_control.complexity;
            enc_control.complexity = 0;
            n = 0;
            while n < enc_control.n_channels_internal {
                self.channel_state[n as usize]
                    .common
                    .controlled_since_last_payload = 0;
                self.channel_state[n as usize].common.prefill_flag = 1;
                n += 1;
            }
        } else {
            if n_blocks_of_10ms * enc_control.api_sample_rate != 100 * n_samples_in
                || n_samples_in < 0
            {
                return ENC_INPUT_INVALID_NO_OF_SAMPLES;
            }
            if 1000 * n_samples_in > enc_control.payload_size_ms * enc_control.api_sample_rate {
                return ENC_INPUT_INVALID_NO_OF_SAMPLES;
            }
        }
        n = 0;
        while n < enc_control.n_channels_internal {
            let force_fs_khz: i32 = if n == 1 {
                self.channel_state[0].common.fs_khz
            } else {
                0
            };
            ret = self.channel_state[n as usize].apply_control(
                enc_control,
                self.allow_bandwidth_switch,
                n,
                force_fs_khz,
            );
            if ret != 0 {
                return ret;
            }
            if self.channel_state[n as usize]
                .common
                .first_frame_after_reset
                != 0
                || transition != 0
            {
                _i = 0;
                while _i < self.channel_state[0].common.n_frames_per_packet {
                    self.channel_state[n as usize].common.lbrr_flags[_i as usize] = 0;
                    _i += 1;
                }
            }
            self.channel_state[n as usize].common.in_dtx =
                self.channel_state[n as usize].common.use_dtx;
            n += 1;
        }
        debug_assert!(
            enc_control.n_channels_internal == 1
                || self.channel_state[0].common.fs_khz == self.channel_state[1].common.fs_khz
        );
        let n_samples_to_buffer_max = 10 * n_blocks_of_10ms * self.channel_state[0].common.fs_khz;
        // Every pass of the loop reads at most one frame from the input.
        let mut buf = [0i16; MAX_FRAME_LENGTH_MS * MAX_API_FS_KHZ as usize];
        loop {
            let mut curr_n_bits_used_lbrr: i32 = 0;
            n_samples_to_buffer = self.channel_state[0].common.frame_length as i32
                - self.channel_state[0].common.input_buf_ix;
            n_samples_to_buffer = n_samples_to_buffer.min(n_samples_to_buffer_max);
            n_samples_from_input = n_samples_to_buffer * self.channel_state[0].common.api_fs_hz
                / (self.channel_state[0].common.fs_khz * 1000);
            if enc_control.n_channels_api == 2 && enc_control.n_channels_internal == 2 {
                let id = self.channel_state[0].common.n_frames_encoded;
                // De-interleave left channel
                for k in 0..n_samples_from_input as usize {
                    buf[k] = float2int16(samples_in[samples_in_off + 2 * k]);
                }
                // Making sure to start both resamplers from the same state when switching from mono to stereo
                if self.n_prev_channels_internal == 1 && id == 0 {
                    self.channel_state[1].common.resampler_state =
                        self.channel_state[0].common.resampler_state;
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix as usize;
                    let [s0, _] = &mut self.channel_state;
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer as usize],
                        &buf[..n_samples_from_input as usize],
                    );
                }
                self.channel_state[0].common.input_buf_ix += n_samples_to_buffer;

                n_samples_to_buffer = self.channel_state[1].common.frame_length as i32
                    - self.channel_state[1].common.input_buf_ix;
                n_samples_to_buffer = n_samples_to_buffer
                    .min(10 * n_blocks_of_10ms * self.channel_state[1].common.fs_khz);
                // De-interleave right channel
                for k in 0..n_samples_from_input as usize {
                    buf[k] = float2int16(samples_in[samples_in_off + 2 * k + 1]);
                }
                {
                    let ix1 = self.channel_state[1].common.input_buf_ix as usize;
                    let [_, s1] = &mut self.channel_state;
                    s1.common.resampler_state.resample(
                        &mut s1.common.input_buf[ix1 + 2..ix1 + 2 + n_samples_to_buffer as usize],
                        &buf[..n_samples_from_input as usize],
                    );
                }
                self.channel_state[1].common.input_buf_ix += n_samples_to_buffer;
            } else if enc_control.n_channels_api == 2 && enc_control.n_channels_internal == 1 {
                // Downmix stereo to mono
                for k in 0..n_samples_from_input as usize {
                    let sum = i32::from(float2int16(
                        samples_in[samples_in_off + 2 * k] + samples_in[samples_in_off + 2 * k + 1],
                    ));
                    buf[k] = ((sum >> 1) + (sum & 1)) as i16;
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix as usize;
                    let [s0, _] = &mut self.channel_state;
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer as usize],
                        &buf[..n_samples_from_input as usize],
                    );
                }
                if self.n_prev_channels_internal == 2
                    && self.channel_state[0].common.n_frames_encoded == 0
                {
                    {
                        let ix1 = self.channel_state[1].common.input_buf_ix as usize;
                        let [_, s1] = &mut self.channel_state;
                        s1.common.resampler_state.resample(
                            &mut s1.common.input_buf[ix1 + 2..],
                            &buf[..n_samples_from_input as usize],
                        );
                    }
                    let frame_len = self.channel_state[0].common.frame_length as i32;
                    let ix0 = self.channel_state[0].common.input_buf_ix;
                    let ix1 = self.channel_state[1].common.input_buf_ix;
                    for k in 0..frame_len {
                        let idx0 = (ix0 + k + 2) as usize;
                        let idx1 = (ix1 + k + 2) as usize;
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
                for k in 0..n_samples_from_input as usize {
                    buf[k] = float2int16(samples_in[samples_in_off + k]);
                }
                {
                    let ix0 = self.channel_state[0].common.input_buf_ix as usize;
                    let [s0, _] = &mut self.channel_state;
                    s0.common.resampler_state.resample(
                        &mut s0.common.input_buf[ix0 + 2..ix0 + 2 + n_samples_to_buffer as usize],
                        &buf[..n_samples_from_input as usize],
                    );
                }
                self.channel_state[0].common.input_buf_ix += n_samples_to_buffer;
            }
            samples_in_off += (n_samples_from_input * enc_control.n_channels_api) as usize;
            n_samples_in -= n_samples_from_input;
            self.allow_bandwidth_switch = 0;
            if self.channel_state[0].common.input_buf_ix
                < self.channel_state[0].common.frame_length as i32
            {
                break;
            }
            debug_assert_eq!(
                self.channel_state[0].common.input_buf_ix,
                self.channel_state[0].common.frame_length as i32
            );
            debug_assert!(
                enc_control.n_channels_internal == 1
                    || self.channel_state[1].common.input_buf_ix
                        == self.channel_state[1].common.frame_length as i32
            );
            if self.channel_state[0].common.n_frames_encoded == 0
                && let Some(ps_range_enc) = ps_range_enc.as_deref_mut()
            {
                let mut icdf: [u8; 2] = [0, 0];
                icdf[0] = (256
                    - (256
                        >> ((self.channel_state[0].common.n_frames_per_packet + 1)
                            * enc_control.n_channels_internal))) as u8;
                ec_enc_icdf(ps_range_enc, 0, &icdf, 8);
                curr_n_bits_used_lbrr = ec_tell(ps_range_enc);
                n = 0;
                while n < enc_control.n_channels_internal {
                    lbrr_symbol = 0;
                    _i = 0;
                    while _i < self.channel_state[n as usize].common.n_frames_per_packet {
                        lbrr_symbol |= ((self.channel_state[n as usize].common.lbrr_flags
                            [_i as usize] as u32)
                            << _i) as i32;
                        _i += 1;
                    }
                    self.channel_state[n as usize].common.lbrr_flag =
                        (if lbrr_symbol > 0 { 1 } else { 0 }) as i8;
                    if lbrr_symbol != 0
                        && self.channel_state[n as usize].common.n_frames_per_packet > 1
                    {
                        ec_enc_icdf(
                            ps_range_enc,
                            lbrr_symbol - 1,
                            LBRR_FLAGS_ICDF_PTR[(self.channel_state[n as usize]
                                .common
                                .n_frames_per_packet
                                - 2) as usize],
                            8,
                        );
                    }
                    n += 1;
                }
                _i = 0;
                while _i < self.channel_state[0].common.n_frames_per_packet {
                    n = 0;
                    while n < enc_control.n_channels_internal {
                        if self.channel_state[n as usize].common.lbrr_flags[_i as usize] != 0 {
                            if enc_control.n_channels_internal == 2 && n == 0 {
                                encode_pred(ps_range_enc, &self.stereo.pred_ix[_i as usize]);
                                if self.channel_state[1].common.lbrr_flags[_i as usize] == 0 {
                                    encode_mid_only(
                                        ps_range_enc,
                                        self.stereo.mid_only_flags[_i as usize],
                                    );
                                }
                            }
                            let cond_coding = if _i > 0
                                && self.channel_state[n as usize].common.lbrr_flags
                                    [(_i - 1) as usize]
                                    != 0
                            {
                                CODE_CONDITIONALLY
                            } else {
                                CODE_INDEPENDENTLY
                            };
                            self.channel_state[n as usize].common.encode_indices(
                                ps_range_enc,
                                _i,
                                1,
                                cond_coding,
                            );
                            encode_pulses(
                                ps_range_enc,
                                i32::from(
                                    self.channel_state[n as usize].common.indices_lbrr[_i as usize]
                                        .signal_type,
                                ),
                                i32::from(
                                    self.channel_state[n as usize].common.indices_lbrr[_i as usize]
                                        .quant_offset_type,
                                ),
                                &mut self.channel_state[n as usize].common.pulses_lbrr[_i as usize],
                                self.channel_state[n as usize].common.frame_length,
                            );
                        }
                        n += 1;
                    }
                    _i += 1;
                }
                n = 0;
                while n < enc_control.n_channels_internal {
                    self.channel_state[n as usize].common.lbrr_flags = [0; 3];
                    n += 1;
                }
                curr_n_bits_used_lbrr = ec_tell(ps_range_enc) - curr_n_bits_used_lbrr;
            }
            hp_variable_cutoff(&mut self.channel_state);
            n_bits = enc_control.bit_rate * enc_control.payload_size_ms / 1000;
            if prefill_flag == 0 {
                // ps_enc.n_bits_used_lbrr is an exponential moving average of the LBRR usage,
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
            n_bits /= self.channel_state[0].common.n_frames_per_packet;
            if enc_control.payload_size_ms == 10 {
                target_rate_bps = i32::from(n_bits as i16) * 100;
            } else {
                target_rate_bps = i32::from(n_bits as i16) * 50;
            }
            target_rate_bps -= self.n_bits_exceeded * 1000 / BITRESERVOIR_DECAY_TIME_MS;
            if self.channel_state[0].common.n_frames_encoded > 0
                && let Some(ps_range_enc) = ps_range_enc.as_deref()
            {
                let bits_balance = ec_tell(ps_range_enc)
                    - self.n_bits_used_lbrr
                    - n_bits * self.channel_state[0].common.n_frames_encoded;
                target_rate_bps -= bits_balance * 1000 / BITRESERVOIR_DECAY_TIME_MS;
            }
            target_rate_bps = if enc_control.bit_rate > 5000 {
                target_rate_bps.clamp(5000, enc_control.bit_rate)
            } else {
                target_rate_bps.clamp(enc_control.bit_rate, 5000)
            };
            if enc_control.n_channels_internal == 2 {
                {
                    let frame_length = self.channel_state[0].common.frame_length;
                    let nfe = self.channel_state[0].common.n_frames_encoded as usize;
                    let speech_activity = self.channel_state[0].common.speech_activity_q8;
                    let fs_khz = self.channel_state[0].common.fs_khz;
                    let frame_len_i32 = self.channel_state[0].common.frame_length as i32;
                    // We need separate mutable borrows for the two channels, so split the array
                    let [s0, s1] = &mut self.channel_state;
                    let x1 = &mut s0.common.input_buf[..frame_length + 2];
                    let x2 = &mut s1.common.input_buf[..frame_length + 2];
                    self.stereo.convert_to_mid_side(
                        x1,
                        x2,
                        nfe,
                        &mut mstarget_rates_bps,
                        target_rate_bps,
                        speech_activity,
                        enc_control.to_mono,
                        fs_khz,
                        frame_len_i32,
                    );
                }
                if i32::from(
                    self.stereo.mid_only_flags
                        [self.channel_state[0].common.n_frames_encoded as usize],
                ) == 0
                {
                    if self.prev_decode_only_middle == 1 {
                        self.channel_state[1].shape = ShapeState::default();
                        self.channel_state[1].common.nsq = NsqState::default();
                        self.channel_state[1].common.prev_nlsfq_q15 = [0; 16];
                        self.channel_state[1].common.low_pass.in_lp_state = [0; 2];
                        self.channel_state[1].common.prev_lag = 100;
                        self.channel_state[1].common.nsq.lag_prev = 100;
                        self.channel_state[1].shape.last_gain_index = 10;
                        self.channel_state[1].common.prev_signal_type =
                            TYPE_NO_VOICE_ACTIVITY as i8;
                        self.channel_state[1].common.nsq.prev_gain_q16 = 65536;
                        self.channel_state[1].common.first_frame_after_reset = 1;
                    }
                    self.channel_state[1].detect_voice_activity(activity);
                } else {
                    self.channel_state[1].common.vad_flags
                        [self.channel_state[0].common.n_frames_encoded as usize] = 0;
                }
                if let Some(ps_range_enc) = ps_range_enc.as_deref_mut() {
                    let nfe = self.channel_state[0].common.n_frames_encoded as usize;
                    encode_pred(ps_range_enc, &self.stereo.pred_ix[nfe]);
                    if i32::from(self.channel_state[1].common.vad_flags[nfe]) == 0 {
                        encode_mid_only(ps_range_enc, self.stereo.mid_only_flags[nfe]);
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
            n = 0;
            while n < enc_control.n_channels_internal {
                let mut max_bits: i32;
                let mut use_cbr: i32;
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
                use_cbr = i32::from(enc_control.use_cbr != 0 && curr_block == tot_blocks - 1);
                if enc_control.n_channels_internal == 1 {
                    channel_rate_bps = target_rate_bps;
                } else {
                    channel_rate_bps = mstarget_rates_bps[n as usize];
                    if n == 0 && mstarget_rates_bps[1] > 0 {
                        use_cbr = 0;
                        max_bits -= enc_control.max_bits / (tot_blocks * 2);
                    }
                }
                if channel_rate_bps > 0 {
                    self.channel_state[n as usize]
                        .common
                        .control_snr(channel_rate_bps);
                    let cond_coding_0: i32 =
                        if self.channel_state[0].common.n_frames_encoded - n <= 0 {
                            CODE_INDEPENDENTLY
                        } else if n > 0 && self.prev_decode_only_middle != 0 {
                            CODE_INDEPENDENTLY_NO_LTP_SCALING
                        } else {
                            CODE_CONDITIONALLY
                        };
                    let ps_range_enc = ps_range_enc.as_deref_mut();
                    self.channel_state[n as usize].encode_frame(
                        n_bytes_out,
                        ps_range_enc,
                        cond_coding_0,
                        max_bits,
                        use_cbr,
                    );
                }
                self.channel_state[n as usize]
                    .common
                    .controlled_since_last_payload = 0;
                self.channel_state[n as usize].common.input_buf_ix = 0;
                self.channel_state[n as usize].common.n_frames_encoded += 1;
                n += 1;
            }
            self.prev_decode_only_middle = i32::from(
                self.stereo.mid_only_flags
                    [(self.channel_state[0].common.n_frames_encoded - 1) as usize],
            );
            if *n_bytes_out > 0
                && self.channel_state[0].common.n_frames_encoded
                    == self.channel_state[0].common.n_frames_per_packet
            {
                flags = 0;
                n = 0;
                while n < enc_control.n_channels_internal {
                    _i = 0;
                    while _i < self.channel_state[n as usize].common.n_frames_per_packet {
                        flags = ((flags as u32) << 1) as i32;
                        flags |=
                            i32::from(self.channel_state[n as usize].common.vad_flags[_i as usize]);
                        _i += 1;
                    }
                    flags = ((flags as u32) << 1) as i32;
                    flags |= i32::from(self.channel_state[n as usize].common.lbrr_flag);
                    n += 1;
                }
                if let Some(ps_range_enc) = ps_range_enc.as_deref_mut() {
                    ec_enc_patch_initial_bits(
                        ps_range_enc,
                        flags as u32,
                        ((self.channel_state[0].common.n_frames_per_packet + 1)
                            * enc_control.n_channels_internal) as u32,
                    );
                }
                if self.channel_state[0].common.in_dtx != 0
                    && (enc_control.n_channels_internal == 1
                        || self.channel_state[1].common.in_dtx != 0)
                {
                    *n_bytes_out = 0;
                }
                self.n_bits_exceeded += *n_bytes_out * 8;
                self.n_bits_exceeded -= enc_control.bit_rate * enc_control.payload_size_ms / 1000;
                self.n_bits_exceeded = self.n_bits_exceeded.clamp(0, 10000);
                let speech_act_thr_for_switch_q8 = (i64::from(
                    (f64::from(SPEECH_ACTIVITY_DTX_THRES * (1 << 8) as f32) + 0.5f64) as i32,
                ) + ((i64::from(
                    (f64::from(
                        (1_f32 - SPEECH_ACTIVITY_DTX_THRES) / MAX_BANDWIDTH_SWITCH_DELAY_MS
                            * (1 << (16 + 8)) as f32,
                    ) + 0.5f64) as i32,
                ) * i64::from(
                    self.time_since_switch_allowed_ms as i16,
                )) >> 16)) as i32;
                if self.channel_state[0].common.speech_activity_q8 < speech_act_thr_for_switch_q8 {
                    self.allow_bandwidth_switch = 1;
                    self.time_since_switch_allowed_ms = 0;
                } else {
                    self.allow_bandwidth_switch = 0;
                    self.time_since_switch_allowed_ms += enc_control.payload_size_ms;
                }
            }
            if n_samples_in == 0 {
                break;
            }
            curr_block += 1;
        }
        self.n_prev_channels_internal = enc_control.n_channels_internal;
        enc_control.allow_bandwidth_switch = self.allow_bandwidth_switch;
        enc_control.in_wb_mode_without_variable_lp = i32::from(
            self.channel_state[0].common.fs_khz == 16
                && self.channel_state[0].common.low_pass.mode == 0,
        );
        enc_control.internal_sample_rate =
            i32::from(self.channel_state[0].common.fs_khz as i16) * 1000;
        enc_control.stereo_width_q14 = if enc_control.to_mono != 0 {
            0
        } else {
            i32::from(self.stereo.smth_width_q14)
        };
        if prefill_flag != 0 {
            enc_control.payload_size_ms = tmp_payload_size_ms;
            enc_control.complexity = tmp_complexity;
            n = 0;
            while n < enc_control.n_channels_internal {
                self.channel_state[n as usize]
                    .common
                    .controlled_since_last_payload = 0;
                self.channel_state[n as usize].common.prefill_flag = 0;
                n += 1;
            }
        }
        enc_control.signal_type = i32::from(self.channel_state[0].common.indices.signal_type);
        enc_control.offset = i32::from(
            QUANTIZATION_OFFSETS_Q10
                [(i32::from(self.channel_state[0].common.indices.signal_type) >> 1) as usize]
                [self.channel_state[0].common.indices.quant_offset_type as usize],
        );
        ret
    }
}

/// Upstream C: silk/control.h:silk_EncControlStruct
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
pub(crate) struct EncoderControl {
    pub n_channels_api: i32,
    pub n_channels_internal: i32,
    pub api_sample_rate: i32,
    pub max_internal_sample_rate: i32,
    pub min_internal_sample_rate: i32,
    pub desired_internal_sample_rate: i32,
    pub payload_size_ms: i32,
    pub bit_rate: i32,
    pub packet_loss_percentage: i32,
    pub complexity: i32,
    pub use_in_band_fec: i32,
    pub use_dred: i32,
    pub lbrr_coded: i32,
    pub use_dtx: i32,
    pub use_cbr: i32,
    pub max_bits: i32,
    pub to_mono: i32,
    pub opus_can_switch: i32,
    pub reduced_dependency: i32,
    pub internal_sample_rate: i32,
    pub allow_bandwidth_switch: i32,
    pub in_wb_mode_without_variable_lp: i32,
    pub stereo_width_q14: i32,
    pub switch_ready: i32,
    pub signal_type: i32,
    pub offset: i32,
}

impl EncoderControl {
    /// Upstream C: silk/check_control_input.c:check_control_input
    #[must_use]
    fn validate(&self) -> i32 {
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
            return ENC_FS_NOT_SUPPORTED;
        }
        if self.payload_size_ms != 10
            && self.payload_size_ms != 20
            && self.payload_size_ms != 40
            && self.payload_size_ms != 60
        {
            return ENC_PACKET_SIZE_NOT_SUPPORTED;
        }
        if self.packet_loss_percentage < 0 || self.packet_loss_percentage > 100 {
            return ENC_INVALID_LOSS_RATE;
        }
        if self.use_dtx < 0 || self.use_dtx > 1 {
            return ENC_INVALID_DTX_SETTING;
        }
        if self.use_cbr < 0 || self.use_cbr > 1 {
            return ENC_INVALID_CBR_SETTING;
        }
        if self.use_in_band_fec < 0 || self.use_in_band_fec > 1 {
            return ENC_INVALID_INBAND_FEC_SETTING;
        }
        if self.n_channels_api < 1 || self.n_channels_api > ENCODER_NUM_CHANNELS {
            return ENC_INVALID_NUMBER_OF_CHANNELS_ERROR;
        }
        if self.n_channels_internal < 1 || self.n_channels_internal > ENCODER_NUM_CHANNELS {
            return ENC_INVALID_NUMBER_OF_CHANNELS_ERROR;
        }
        if self.n_channels_internal > self.n_channels_api {
            return ENC_INVALID_NUMBER_OF_CHANNELS_ERROR;
        }
        if self.complexity < 0 || self.complexity > 10 {
            return ENC_INVALID_COMPLEXITY_SETTING;
        }
        NO_ERROR
    }
}

/// Upstream C: silk/check_control_input.c:check_control_input
#[inline]
fn api_sample_rate_supported(api_sample_rate: i32) -> bool {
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
            use_in_band_fec: 0,
            use_dred: 0,
            lbrr_coded: 0,
            use_dtx: 0,
            use_cbr: 0,
            max_bits: 0,
            to_mono: 0,
            opus_can_switch: 0,
            reduced_dependency: 0,
            internal_sample_rate: 0,
            allow_bandwidth_switch: 0,
            in_wb_mode_without_variable_lp: 0,
            stereo_width_q14: 0,
            switch_ready: 0,
            signal_type: 0,
            offset: 0,
        }
    }

    #[test]
    fn valid_control_returns_no_error() {
        let ctrl = baseline_control();
        assert_eq!(ctrl.validate(), NO_ERROR);
    }

    #[test]
    fn invalid_payload_size_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.payload_size_ms = 15;
        assert_eq!(ctrl.validate(), ENC_PACKET_SIZE_NOT_SUPPORTED);
    }

    #[test]
    fn invalid_loss_rate_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.packet_loss_percentage = 101;
        assert_eq!(ctrl.validate(), ENC_INVALID_LOSS_RATE);
    }

    #[test]
    fn invalid_complexity_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.complexity = 11;
        assert_eq!(ctrl.validate(), ENC_INVALID_COMPLEXITY_SETTING);
    }

    #[test]
    fn invalid_channel_relationship_returns_expected_error() {
        let mut ctrl = baseline_control();
        ctrl.n_channels_api = 1;
        ctrl.n_channels_internal = 2;
        assert_eq!(ctrl.validate(), ENC_INVALID_NUMBER_OF_CHANNELS_ERROR);
    }

    #[test]
    #[cfg(not(feature = "qext"))]
    fn non_qext_rejects_96k_api_rate() {
        let mut ctrl = baseline_control();
        ctrl.api_sample_rate = 96_000;
        assert_eq!(ctrl.validate(), ENC_FS_NOT_SUPPORTED);
    }

    #[test]
    #[cfg(feature = "qext")]
    fn qext_accepts_96k_api_rate() {
        let mut ctrl = baseline_control();
        ctrl.api_sample_rate = 96_000;
        assert_eq!(ctrl.validate(), NO_ERROR);
    }
}
