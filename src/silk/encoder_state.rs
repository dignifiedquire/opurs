//! Encoder state of a single channel, without the floating-point part.
//!
//! Upstream C: `silk/control_codec.c`
//! Upstream C: `silk/control_audio_bandwidth.c`
//! Upstream C: `silk/control_SNR.c`
//! Upstream C: `silk/init_encoder.c`

use crate::{
    arch::Arch,
    silk::{
        constants::{
            LA_SHAPE_MS, MAX_API_FS_KHZ, MAX_DEL_DEC_STATES, MAX_FS_KHZ, MAX_LPC_ORDER,
            MAX_NB_SUBFR, MIN_LPC_ORDER, SUB_FRAME_LENGTH_MS, TRANSITION_FRAMES,
            TYPE_NO_VOICE_ACTIVITY,
        },
        encoder::EncoderControl,
        errors::{ENC_PACKET_SIZE_NOT_SUPPORTED, NO_ERROR},
        fixed_point::lin2log,
        float::{
            encoder_state::EncoderState,
            math::{float2short_array, short2float_array},
        },
        indices::{SideInfoIndices, UNIFORM4_ICDF, UNIFORM6_ICDF, UNIFORM8_ICDF},
        nlsf_codebook::NlsfCodebook,
        nlsf_tables::{NLSF_CB_NB_MB, NLSF_CB_WB},
        nsq::{NsqConfig, NsqState},
        pitch_lags::{
            PE_MAX_COMPLEX, PE_MID_COMPLEX, PE_MIN_COMPLEX, PITCH_CONTOUR_10_MS_ICDF,
            PITCH_CONTOUR_10_MS_NB_ICDF, PITCH_CONTOUR_ICDF, PITCH_CONTOUR_NB_ICDF,
        },
        resampler::ResamplerState,
        tuning_parameters::{VARIABLE_HP_MIN_CUTOFF_HZ, WARPING_MULTIPLIER},
        vad::VadState,
        variable_cutoff::LowPassState,
    },
};

/* These tables hold SNR values divided by 21 (so they fit in 8 bits)
for different target bitrates spaced at 400 bps interval. The first
10 values are omitted (0-4 kb/s) because they're all zeros.
These tables were obtained by running different SNRs through the
encoder and measuring the active bitrate. */
const TARGET_RATE_NB_21: [u8; 107] = [
    0, 15, 39, 52, 61, 68, 74, 79, 84, 88, 92, 95, 99, 102, 105, 108, 111, 114, 117, 119, 122, 124,
    126, 129, 131, 133, 135, 137, 139, 142, 143, 145, 147, 149, 151, 153, 155, 157, 158, 160, 162,
    163, 165, 167, 168, 170, 171, 173, 174, 176, 177, 179, 180, 182, 183, 185, 186, 187, 189, 190,
    192, 193, 194, 196, 197, 199, 200, 201, 203, 204, 205, 207, 208, 209, 211, 212, 213, 215, 216,
    217, 219, 220, 221, 223, 224, 225, 227, 228, 230, 231, 232, 234, 235, 236, 238, 239, 241, 242,
    243, 245, 246, 248, 249, 250, 252, 253, 255,
];

const TARGET_RATE_MB_21: [u8; 155] = [
    0, 0, 28, 43, 52, 59, 65, 70, 74, 78, 81, 85, 87, 90, 93, 95, 98, 100, 102, 105, 107, 109, 111,
    113, 115, 116, 118, 120, 122, 123, 125, 127, 128, 130, 131, 133, 134, 136, 137, 138, 140, 141,
    143, 144, 145, 147, 148, 149, 151, 152, 153, 154, 156, 157, 158, 159, 160, 162, 163, 164, 165,
    166, 167, 168, 169, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185,
    186, 187, 188, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
    203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 214, 215, 216, 217, 218, 219, 220,
    221, 222, 223, 224, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 236, 237,
    238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
];

const TARGET_RATE_WB_21: [u8; 191] = [
    0, 0, 0, 8, 29, 41, 49, 56, 62, 66, 70, 74, 77, 80, 83, 86, 88, 91, 93, 95, 97, 99, 101, 103,
    105, 107, 108, 110, 112, 113, 115, 116, 118, 119, 121, 122, 123, 125, 126, 127, 129, 130, 131,
    132, 134, 135, 136, 137, 138, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152,
    153, 154, 156, 157, 158, 159, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
    171, 172, 173, 174, 175, 176, 177, 177, 178, 179, 180, 181, 181, 182, 183, 184, 185, 185, 186,
    187, 188, 189, 189, 190, 191, 192, 192, 193, 194, 195, 195, 196, 197, 198, 198, 199, 200, 200,
    201, 202, 203, 203, 204, 205, 206, 206, 207, 208, 209, 209, 210, 211, 211, 212, 213, 214, 214,
    215, 216, 216, 217, 218, 219, 219, 220, 221, 221, 222, 223, 224, 224, 225, 226, 226, 227, 228,
    229, 229, 230, 231, 232, 232, 233, 234, 234, 235, 236, 237, 237, 238, 239, 240, 240, 241, 242,
    243, 243, 244, 245, 246, 246, 247, 248, 249, 249, 250, 251, 252, 253, 255,
];

/// Upstream C: silk/structs.h:silk_encoder_state
#[derive(Copy, Clone, derive_more::Debug)]
#[repr(C)]
pub(crate) struct CommonEncoderState {
    #[debug(skip)]
    pub in_hp_state: [i32; 2],
    pub variable_hp_smth1_q15: i32,
    pub variable_hp_smth2_q15: i32,
    pub low_pass: LowPassState,
    pub vad: VadState,
    pub nsq: NsqState,
    #[debug(skip)]
    pub prev_nlsfq_q15: [i16; 16],
    pub speech_activity_q8: i32,
    pub allow_bandwidth_switch: i32,
    pub lbrr_prev_last_gain_index: i8,
    pub prev_signal_type: i8,
    pub prev_lag: i32,
    pub pitch_lpc_win_length: i32,
    pub max_pitch_lag: i32,
    pub api_fs_hz: i32,
    pub prev_api_fs_hz: i32,
    pub max_internal_fs_hz: i32,
    pub min_internal_fs_hz: i32,
    pub desired_internal_fs_hz: i32,
    pub fs_khz: i32,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub la_pitch: i32,
    pub la_shape: i32,
    pub shape_win_length: i32,
    pub target_rate_bps: i32,
    pub packet_size_ms: i32,
    pub packet_loss_perc: i32,
    pub frame_counter: i32,
    pub complexity: i32,
    pub n_states_delayed_decision: i32,
    pub use_interpolated_nlsfs: i32,
    pub shaping_lpc_order: i32,
    pub predict_lpc_order: i32,
    pub pitch_estimation_complexity: i32,
    pub pitch_estimation_lpc_order: i32,
    pub pitch_estimation_threshold_q16: i32,
    pub sum_log_gain_q7: i32,
    pub nlsf_msvq_survivors: i32,
    pub first_frame_after_reset: i32,
    pub controlled_since_last_payload: i32,
    pub warping_q16: i32,
    pub use_cbr: i32,
    pub prefill_flag: i32,
    #[debug(skip)]
    pub pitch_lag_low_bits_icdf: &'static [u8],
    #[debug(skip)]
    pub pitch_contour_icdf: &'static [u8],
    pub nlsf_codebook: &'static NlsfCodebook,
    pub input_quality_bands_q15: [i32; 4],
    pub input_tilt_q15: i32,
    pub snr_db_q7: i32,
    pub vad_flags: [i8; 3],
    pub lbrr_flag: i8,
    pub lbrr_flags: [i32; 3],
    pub indices: SideInfoIndices,
    #[debug(skip)]
    pub pulses: [i8; 320],
    pub arch: Arch,
    #[debug(skip)]
    pub input_buf: [i16; 322],
    pub input_buf_ix: i32,
    pub n_frames_per_packet: i32,
    pub n_frames_encoded: i32,
    pub n_channels_api: i32,
    pub n_channels_internal: i32,
    pub channel_nb: i32,
    pub frames_since_onset: i32,
    pub ec_prev_signal_type: i32,
    pub ec_prev_lag_index: i16,
    pub resampler_state: ResamplerState,
    pub use_dtx: i32,
    pub in_dtx: i32,
    pub no_speech_counter: i32,
    pub use_in_band_fec: i32,
    pub lbrr_enabled: i32,
    pub lbrr_gain_increases: i32,
    pub indices_lbrr: [SideInfoIndices; 3],
    #[debug(skip)]
    pub pulses_lbrr: [[i8; 320]; 3],
}

impl CommonEncoderState {
    /// Extract the read-only config fields needed by the NSQ pipeline.
    #[must_use]
    pub(crate) fn nsq_config(&self) -> NsqConfig {
        NsqConfig {
            nb_subfr: self.nb_subfr,
            frame_length: self.frame_length,
            subfr_length: self.subfr_length,
            ltp_mem_length: self.ltp_mem_length,
            predict_lpc_order: self.predict_lpc_order,
            shaping_lpc_order: self.shaping_lpc_order,
            n_states_delayed_decision: self.n_states_delayed_decision,
            warping_q16: self.warping_q16,
            arch: self.arch,
        }
    }

    /// Upstream C: silk/control_codec.c:silk_setup_complexity
    fn setup_complexity(&mut self, complexity: i32) {
        debug_assert!((0..=10).contains(&complexity));
        if complexity < 1 {
            self.pitch_estimation_complexity = PE_MIN_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 6;
            self.shaping_lpc_order = 12;
            self.la_shape = 3 * self.fs_khz;
            self.n_states_delayed_decision = 1;
            self.use_interpolated_nlsfs = 0;
            self.nlsf_msvq_survivors = 2;
            self.warping_q16 = 0;
        } else if complexity < 2 {
            self.pitch_estimation_complexity = PE_MID_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 8;
            self.shaping_lpc_order = 14;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 1;
            self.use_interpolated_nlsfs = 0;
            self.nlsf_msvq_survivors = 3;
            self.warping_q16 = 0;
        } else if complexity < 3 {
            self.pitch_estimation_complexity = PE_MIN_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 6;
            self.shaping_lpc_order = 12;
            self.la_shape = 3 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = 0;
            self.nlsf_msvq_survivors = 2;
            self.warping_q16 = 0;
        } else if complexity < 4 {
            self.pitch_estimation_complexity = PE_MID_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 8;
            self.shaping_lpc_order = 14;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = 0;
            self.nlsf_msvq_survivors = 4;
            self.warping_q16 = 0;
        } else if complexity < 6 {
            self.pitch_estimation_complexity = PE_MID_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.74f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 10;
            self.shaping_lpc_order = 16;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = 1;
            self.nlsf_msvq_survivors = 6;
            self.warping_q16 =
                self.fs_khz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        } else if complexity < 8 {
            self.pitch_estimation_complexity = PE_MID_COMPLEX;
            self.pitch_estimation_threshold_q16 = (0.72f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 12;
            self.shaping_lpc_order = 20;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 3;
            self.use_interpolated_nlsfs = 1;
            self.nlsf_msvq_survivors = 8;
            self.warping_q16 =
                self.fs_khz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        } else {
            self.pitch_estimation_complexity = PE_MAX_COMPLEX as i32;
            self.pitch_estimation_threshold_q16 = (0.7f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 16;
            self.shaping_lpc_order = 24;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = MAX_DEL_DEC_STATES;
            self.use_interpolated_nlsfs = 1;
            self.nlsf_msvq_survivors = 16;
            self.warping_q16 =
                self.fs_khz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        }
        self.pitch_estimation_lpc_order =
            self.pitch_estimation_lpc_order.min(self.predict_lpc_order);
        self.shape_win_length = SUB_FRAME_LENGTH_MS as i32 * self.fs_khz + 2 * self.la_shape;
        self.complexity = complexity;
        debug_assert!(self.pitch_estimation_lpc_order <= 16);
        debug_assert!(self.shaping_lpc_order <= 24);
        debug_assert!(self.n_states_delayed_decision <= 4);
        debug_assert!(self.warping_q16 <= 32767);
        debug_assert!(self.la_shape <= 5 * 16);
        debug_assert!(self.shape_win_length <= 15 * 16);
    }

    /// Upstream C: silk/control_codec.c:silk_setup_LBRR
    #[inline]
    fn setup_lbrr(&mut self, enc_control: &EncoderControl) {
        let lbrr_in_previous_packet: i32 = self.lbrr_enabled;
        self.lbrr_enabled = enc_control.lbrr_coded;
        if self.lbrr_enabled != 0 {
            if lbrr_in_previous_packet == 0 {
                self.lbrr_gain_increases = 7;
            } else {
                self.lbrr_gain_increases = (7
                    - ((i64::from(self.packet_loss_perc)
                        * i64::from((0.2f64 * f64::from((1) << 16) + 0.5f64) as i32 as i16))
                        >> 16) as i32)
                    .max(3);
            }
        }
    }

    /// Upstream C: silk/control_audio_bandwidth.c:silk_control_audio_bandwidth
    fn control_audio_bandwidth(&mut self, enc_control: &mut EncoderControl) -> i32 {
        let mut fs_khz: i32;
        let mut orig_khz: i32;
        let mut fs_hz: i32;
        orig_khz = self.fs_khz;
        if orig_khz == 0 {
            orig_khz = self.low_pass.saved_fs_khz;
        }
        fs_khz = orig_khz;
        fs_hz = i32::from(fs_khz as i16) * 1000;
        if fs_hz == 0 {
            fs_hz = if self.desired_internal_fs_hz < self.api_fs_hz {
                self.desired_internal_fs_hz
            } else {
                self.api_fs_hz
            };
            fs_khz = fs_hz / 1000;
        } else if fs_hz > self.api_fs_hz
            || fs_hz > self.max_internal_fs_hz
            || fs_hz < self.min_internal_fs_hz
        {
            fs_hz = self.api_fs_hz;
            fs_hz = if fs_hz < self.max_internal_fs_hz {
                fs_hz
            } else {
                self.max_internal_fs_hz
            };
            fs_hz = if fs_hz > self.min_internal_fs_hz {
                fs_hz
            } else {
                self.min_internal_fs_hz
            };
            fs_khz = fs_hz / 1000;
        } else {
            if self.low_pass.transition_frame_no >= TRANSITION_FRAMES as i32 {
                self.low_pass.mode = 0;
            }
            if self.allow_bandwidth_switch != 0 || enc_control.opus_can_switch != 0 {
                if i32::from(orig_khz as i16) * 1000 > self.desired_internal_fs_hz {
                    if self.low_pass.mode == 0 {
                        self.low_pass.transition_frame_no = TRANSITION_FRAMES as i32;
                        self.low_pass.in_lp_state.fill(0);
                    }
                    if enc_control.opus_can_switch != 0 {
                        self.low_pass.mode = 0;
                        fs_khz = if orig_khz == 16 { 12 } else { 8 };
                    } else if self.low_pass.transition_frame_no <= 0 {
                        enc_control.switch_ready = 1;
                        enc_control.max_bits -=
                            enc_control.max_bits * 5 / (enc_control.payload_size_ms + 5);
                    } else {
                        self.low_pass.mode = -(2);
                    }
                } else if (i32::from(orig_khz as i16) * 1000) < self.desired_internal_fs_hz {
                    if enc_control.opus_can_switch != 0 {
                        fs_khz = if orig_khz == 8 { 12 } else { 16 };
                        self.low_pass.transition_frame_no = 0;
                        self.low_pass.in_lp_state.fill(0);
                        self.low_pass.mode = 1;
                    } else if self.low_pass.mode == 0 {
                        enc_control.switch_ready = 1;
                        enc_control.max_bits -=
                            enc_control.max_bits * 5 / (enc_control.payload_size_ms + 5);
                    } else {
                        self.low_pass.mode = 1;
                    }
                } else if self.low_pass.mode < 0 {
                    self.low_pass.mode = 1;
                }
            }
        }
        fs_khz
    }

    ///
    /// Control SNR of residual quantizer
    ///
    /// ps_enc_c         I/O  Pointer to Silk encoder state
    /// target_rate_bps I    Target max bitrate (bps)
    /// Upstream C: silk/control_SNR.c:silk_control_SNR
    pub(crate) fn control_snr(&mut self, mut target_rate_bps: i32) {
        self.target_rate_bps = target_rate_bps;
        if self.nb_subfr == 2 {
            target_rate_bps -= 2000 + self.fs_khz / 16;
        }
        let snr_table: &[u8] = if self.fs_khz == 8 {
            &TARGET_RATE_NB_21
        } else if self.fs_khz == 12 {
            &TARGET_RATE_MB_21
        } else {
            &TARGET_RATE_WB_21
        };
        let id = (target_rate_bps + 200) / 400;
        let id = (id - 10).min(snr_table.len() as i32 - 1);
        if id <= 0 {
            self.snr_db_q7 = 0;
        } else {
            self.snr_db_q7 = i32::from(snr_table[id as usize]) * 21;
        }
    }
}

impl Default for CommonEncoderState {
    fn default() -> Self {
        Self {
            in_hp_state: [0; 2],
            variable_hp_smth1_q15: 0,
            variable_hp_smth2_q15: 0,
            low_pass: Default::default(),
            vad: Default::default(),
            nsq: Default::default(),
            prev_nlsfq_q15: [0; 16],
            speech_activity_q8: 0,
            allow_bandwidth_switch: 0,
            lbrr_prev_last_gain_index: 0,
            prev_signal_type: 0,
            prev_lag: 0,
            pitch_lpc_win_length: 0,
            max_pitch_lag: 0,
            api_fs_hz: 0,
            prev_api_fs_hz: 0,
            max_internal_fs_hz: 0,
            min_internal_fs_hz: 0,
            desired_internal_fs_hz: 0,
            fs_khz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            la_pitch: 0,
            la_shape: 0,
            shape_win_length: 0,
            target_rate_bps: 0,
            packet_size_ms: 0,
            packet_loss_perc: 0,
            frame_counter: 0,
            complexity: 0,
            n_states_delayed_decision: 0,
            use_interpolated_nlsfs: 0,
            shaping_lpc_order: 0,
            predict_lpc_order: 0,
            pitch_estimation_complexity: 0,
            pitch_estimation_lpc_order: 0,
            pitch_estimation_threshold_q16: 0,
            sum_log_gain_q7: 0,
            nlsf_msvq_survivors: 0,
            first_frame_after_reset: 0,
            controlled_since_last_payload: 0,
            warping_q16: 0,
            use_cbr: 0,
            prefill_flag: 0,
            pitch_lag_low_bits_icdf: &[],
            pitch_contour_icdf: &[],
            nlsf_codebook: &NLSF_CB_NB_MB,
            input_quality_bands_q15: [0; 4],
            input_tilt_q15: 0,
            snr_db_q7: 0,
            vad_flags: [0; 3],
            lbrr_flag: 0,
            lbrr_flags: [0; 3],
            indices: Default::default(),
            pulses: [0; 320],
            arch: Arch::default(),
            input_buf: [0; 322],
            input_buf_ix: 0,
            n_frames_per_packet: 0,
            n_frames_encoded: 0,
            n_channels_api: 0,
            n_channels_internal: 0,
            channel_nb: 0,
            frames_since_onset: 0,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            resampler_state: Default::default(),
            use_dtx: 0,
            in_dtx: 0,
            no_speech_counter: 0,
            use_in_band_fec: 0,
            lbrr_enabled: 0,
            lbrr_gain_increases: 0,
            indices_lbrr: [Default::default(); 3],
            pulses_lbrr: [[0; 320]; 3],
        }
    }
}

impl EncoderState {
    /// Upstream C: silk/control_codec.c:silk_control_encoder
    pub(crate) fn apply_control(
        &mut self,
        enc_control: &mut EncoderControl,
        allow_bw_switch: i32,
        channel_nb: i32,
        force_fs_khz: i32,
    ) -> i32 {
        let mut fs_khz: i32;
        let mut ret: i32 = 0;
        self.common.use_dtx = enc_control.use_dtx;
        self.common.use_cbr = enc_control.use_cbr;
        self.common.api_fs_hz = enc_control.api_sample_rate;
        self.common.max_internal_fs_hz = enc_control.max_internal_sample_rate;
        self.common.min_internal_fs_hz = enc_control.min_internal_sample_rate;
        self.common.desired_internal_fs_hz = enc_control.desired_internal_sample_rate;
        self.common.use_in_band_fec = enc_control.use_in_band_fec;
        self.common.n_channels_api = enc_control.n_channels_api;
        self.common.n_channels_internal = enc_control.n_channels_internal;
        self.common.allow_bandwidth_switch = allow_bw_switch;
        self.common.channel_nb = channel_nb;
        if self.common.controlled_since_last_payload != 0 && self.common.prefill_flag == 0 {
            if self.common.api_fs_hz != self.common.prev_api_fs_hz && self.common.fs_khz > 0 {
                ret += self.setup_resamplers(self.common.fs_khz);
            }
            return ret;
        }
        fs_khz = self.common.control_audio_bandwidth(enc_control);
        if force_fs_khz != 0 {
            fs_khz = force_fs_khz;
        }
        ret += self.setup_resamplers(fs_khz);
        ret += self.setup_fs(fs_khz, enc_control.payload_size_ms);
        self.common.setup_complexity(enc_control.complexity);
        self.common.packet_loss_perc = enc_control.packet_loss_percentage;
        self.common.setup_lbrr(enc_control);
        self.common.controlled_since_last_payload = 1;
        ret
    }

    /// Upstream C: silk/control_codec.c:silk_setup_resamplers
    fn setup_resamplers(&mut self, fs_khz: i32) -> i32 {
        // Two 20 ms frames and the shaping lookahead.
        const MAX_BUF_MS: usize = 2 * MAX_NB_SUBFR * SUB_FRAME_LENGTH_MS + LA_SHAPE_MS as usize;
        let mut ret: i32 = NO_ERROR;
        if self.common.fs_khz != fs_khz || self.common.prev_api_fs_hz != self.common.api_fs_hz {
            if self.common.fs_khz == 0 {
                ret += self
                    .common
                    .resampler_state
                    .init(self.common.api_fs_hz, fs_khz * 1000, 1);
            } else {
                let buf_length_ms: i32 =
                    (((self.common.nb_subfr * 5) as u32) << 1) as i32 + LA_SHAPE_MS;
                let old_buf_samples: i32 = buf_length_ms * self.common.fs_khz;
                let new_buf_samples: i32 = buf_length_ms * fs_khz;
                let vla = (if old_buf_samples > new_buf_samples {
                    old_buf_samples
                } else {
                    new_buf_samples
                }) as usize;
                let mut x_buf_fix = [0i16; MAX_BUF_MS * MAX_FS_KHZ];
                let x_buf_fix = &mut x_buf_fix[..vla];
                float2short_array(
                    &mut x_buf_fix[..old_buf_samples as usize],
                    &self.x_buf[..old_buf_samples as usize],
                );

                /* Initialize resampler for temporary resampling of x_buf data to api_fs_hz */
                let mut temp_resampler_state = ResamplerState::default();
                ret += temp_resampler_state.init(
                    i32::from(self.common.fs_khz as i16) * 1000,
                    self.common.api_fs_hz,
                    0,
                );

                /* Calculate number of samples to temporarily upsample */
                let api_buf_samples: i32 = buf_length_ms * (self.common.api_fs_hz / 1000);

                /* Temporary resampling of x_buf data to api_fs_hz */
                let mut x_buf_api_fs_hz = [0i16; MAX_BUF_MS * MAX_API_FS_KHZ as usize];
                let x_buf_api_fs_hz = &mut x_buf_api_fs_hz[..api_buf_samples as usize];
                temp_resampler_state
                    .resample(x_buf_api_fs_hz, &x_buf_fix[..old_buf_samples as usize]);
                ret += self.common.resampler_state.init(
                    self.common.api_fs_hz,
                    i32::from(fs_khz as i16) * 1000,
                    1,
                );
                self.common
                    .resampler_state
                    .resample(x_buf_fix, &x_buf_api_fs_hz[..api_buf_samples as usize]);
                short2float_array(
                    &mut self.x_buf[..new_buf_samples as usize],
                    &x_buf_fix[..new_buf_samples as usize],
                );
            }
        }
        self.common.prev_api_fs_hz = self.common.api_fs_hz;
        ret
    }

    /// Upstream C: silk/control_codec.c:silk_setup_fs
    fn setup_fs(&mut self, fs_khz: i32, packet_size_ms: i32) -> i32 {
        let mut ret: i32 = NO_ERROR;
        if packet_size_ms != self.common.packet_size_ms {
            if packet_size_ms != 10
                && packet_size_ms != 20
                && packet_size_ms != 40
                && packet_size_ms != 60
            {
                ret = ENC_PACKET_SIZE_NOT_SUPPORTED;
            }
            if packet_size_ms <= 10 {
                self.common.n_frames_per_packet = 1;
                self.common.nb_subfr = if packet_size_ms == 10 { 2 } else { 1 };
                self.common.frame_length = packet_size_ms as usize * fs_khz as usize;
                self.common.pitch_lpc_win_length =
                    i32::from((10 + ((2) << 1)) as i16) * i32::from(fs_khz as i16);
                if self.common.fs_khz == 8 {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_NB_ICDF;
                } else {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_ICDF;
                }
            } else {
                self.common.n_frames_per_packet = packet_size_ms / (5 * 4);
                self.common.nb_subfr = MAX_NB_SUBFR;
                self.common.frame_length = 20 * fs_khz as usize;
                self.common.pitch_lpc_win_length =
                    i32::from((20 + ((2) << 1)) as i16) * i32::from(fs_khz as i16);
                if self.common.fs_khz == 8 {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_NB_ICDF;
                } else {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_ICDF;
                }
            }
            self.common.packet_size_ms = packet_size_ms;
            self.common.target_rate_bps = 0;
        }
        debug_assert!(fs_khz == 8 || fs_khz == 12 || fs_khz == 16);
        debug_assert!(self.common.nb_subfr == 2 || self.common.nb_subfr == 4);
        if self.common.fs_khz != fs_khz {
            self.shape = Default::default();
            self.common.nsq = Default::default();
            self.common.prev_nlsfq_q15.fill(0);
            self.common.low_pass.in_lp_state.fill(0);
            self.common.input_buf_ix = 0;
            self.common.n_frames_encoded = 0;
            self.common.target_rate_bps = 0;
            self.common.prev_lag = 100;
            self.common.first_frame_after_reset = 1;
            self.shape.last_gain_index = 10;
            self.common.nsq.lag_prev = 100;
            self.common.nsq.prev_gain_q16 = 65536;
            self.common.prev_signal_type = TYPE_NO_VOICE_ACTIVITY as i8;
            self.common.fs_khz = fs_khz;
            if self.common.fs_khz == 8 {
                if self.common.nb_subfr == MAX_NB_SUBFR {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_NB_ICDF;
                } else {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_NB_ICDF;
                }
            } else if self.common.nb_subfr == MAX_NB_SUBFR {
                self.common.pitch_contour_icdf = &PITCH_CONTOUR_ICDF;
            } else {
                self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_ICDF;
            }
            if self.common.fs_khz == 8 || self.common.fs_khz == 12 {
                self.common.predict_lpc_order = MIN_LPC_ORDER as i32;
                self.common.nlsf_codebook = &NLSF_CB_NB_MB;
            } else {
                self.common.predict_lpc_order = MAX_LPC_ORDER as i32;
                self.common.nlsf_codebook = &NLSF_CB_WB;
            }
            self.common.subfr_length = SUB_FRAME_LENGTH_MS * fs_khz as usize;
            self.common.frame_length = self.common.subfr_length * self.common.nb_subfr;
            self.common.ltp_mem_length = 20 * fs_khz as usize;
            self.common.la_pitch = 2 * i32::from(fs_khz as i16);
            self.common.max_pitch_lag = 18 * i32::from(fs_khz as i16);
            if self.common.nb_subfr == MAX_NB_SUBFR {
                self.common.pitch_lpc_win_length =
                    i32::from((20 + ((2) << 1)) as i16) * i32::from(fs_khz as i16);
            } else {
                self.common.pitch_lpc_win_length =
                    i32::from((10 + ((2) << 1)) as i16) * i32::from(fs_khz as i16);
            }
            if self.common.fs_khz == 16 {
                self.common.pitch_lag_low_bits_icdf = &UNIFORM8_ICDF;
            } else if self.common.fs_khz == 12 {
                self.common.pitch_lag_low_bits_icdf = &UNIFORM6_ICDF;
            } else {
                self.common.pitch_lag_low_bits_icdf = &UNIFORM4_ICDF;
            }
        }
        debug_assert!(self.common.subfr_length * self.common.nb_subfr == self.common.frame_length);
        ret
    }

    /// Upstream C: silk/init_encoder.c:silk_init_encoder
    pub(crate) fn reset(&mut self, arch: Arch) {
        *self = Default::default();
        self.common.arch = arch;
        self.common.variable_hp_smth1_q15 =
            (((lin2log((f64::from(VARIABLE_HP_MIN_CUTOFF_HZ * ((1) << 16)) + 0.5f64) as i32)
                - ((16) << 7)) as u32)
                << 8) as i32;
        self.common.variable_hp_smth2_q15 = self.common.variable_hp_smth1_q15;
        self.common.first_frame_after_reset = 1;
        self.common.vad.reset();
    }
}
