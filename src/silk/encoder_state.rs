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
        },
        encoder::EncoderControl,
        errors::SilkError,
        fixed_point::{lin2log, smulwb},
        float::{
            encoder_state::EncoderState,
            math::{float2short_array, short2float_array},
        },
        indices::{SideInfoIndices, SignalType, UNIFORM4_ICDF, UNIFORM6_ICDF, UNIFORM8_ICDF},
        nlsf_codebook::NlsfCodebook,
        nlsf_tables::{NLSF_CB_NB_MB, NLSF_CB_WB},
        nsq::{NsqConfig, NsqState},
        pitch_lags::{
            PITCH_CONTOUR_10_MS_ICDF, PITCH_CONTOUR_10_MS_NB_ICDF, PITCH_CONTOUR_ICDF,
            PITCH_CONTOUR_NB_ICDF, PitchComplexity,
        },
        resampler::{ResamplerState, ResamplerUser},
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

/// The part of a channel's state without floating-point values.
///
/// Lengths, lags and lookaheads are in samples at the internal rate `fs_khz`.
///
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
    pub allow_bandwidth_switch: bool,
    pub lbrr_prev_last_gain_index: i8,
    pub prev_signal_type: SignalType,
    pub prev_lag: usize,
    pub pitch_lpc_win_length: usize,
    pub max_pitch_lag: usize,
    pub api_fs_hz: u32,
    pub prev_api_fs_hz: u32,
    pub max_internal_fs_hz: u32,
    pub min_internal_fs_hz: u32,
    pub desired_internal_fs_hz: u32,
    pub fs_khz: usize,
    /// The subframes of 5 ms in a frame, 2 or 4.
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub la_pitch: usize,
    pub la_shape: usize,
    pub shape_win_length: usize,
    pub target_rate_bps: i32,
    pub packet_size_ms: u32,
    pub packet_loss_perc: u8,
    pub frame_counter: u32,
    pub complexity: u8,
    pub n_states_delayed_decision: usize,
    pub use_interpolated_nlsfs: bool,
    pub shaping_lpc_order: usize,
    pub predict_lpc_order: usize,
    pub pitch_estimation_complexity: PitchComplexity,
    pub pitch_estimation_lpc_order: usize,
    pub pitch_estimation_threshold_q16: i32,
    /// Accumulates log2 of the LTP gains of voiced subframes, to limit the next ones.
    pub sum_log_gain_q7: i32,
    pub nlsf_msvq_survivors: usize,
    /// Restricts prediction until a frame is coded.
    pub first_frame_after_reset: bool,
    /// Keeps the settings of [`EncoderState::apply_control`] until a frame is coded.
    pub controlled_since_last_payload: bool,
    pub warping_q16: i32,
    pub use_cbr: bool,
    pub prefill_flag: bool,
    #[debug(skip)]
    pub pitch_lag_low_bits_icdf: &'static [u8],
    #[debug(skip)]
    pub pitch_contour_icdf: &'static [u8],
    pub nlsf_codebook: &'static NlsfCodebook,
    pub input_quality_bands_q15: [i32; 4],
    pub input_tilt_q15: i32,
    pub snr_db_q7: i32,
    pub vad_flags: [bool; 3],
    pub lbrr_flag: bool,
    pub lbrr_flags: [bool; 3],
    pub indices: SideInfoIndices,
    #[debug(skip)]
    pub pulses: [i8; 320],
    pub arch: Arch,
    #[debug(skip)]
    pub input_buf: [i16; 322],
    pub input_buf_ix: usize,
    pub n_frames_per_packet: usize,
    /// The coded frames of the current packet.
    pub n_frames_encoded: usize,
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub channel_nb: usize,
    pub frames_since_onset: usize,
    pub ec_prev_signal_type: SignalType,
    pub ec_prev_lag_index: i16,
    pub resampler_state: ResamplerState,
    pub use_dtx: bool,
    pub in_dtx: bool,
    /// Counts consecutive frames without speech for DTX.
    pub no_speech_counter: usize,
    /// Only stored for queries. [`Self::lbrr_enabled`] turns the redundancy on.
    pub use_in_band_fec: bool,
    pub lbrr_enabled: bool,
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
    fn setup_complexity(&mut self, complexity: u8) {
        debug_assert!(complexity <= 10);
        if complexity < 1 {
            self.pitch_estimation_complexity = PitchComplexity::Min;
            self.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 6;
            self.shaping_lpc_order = 12;
            self.la_shape = 3 * self.fs_khz;
            self.n_states_delayed_decision = 1;
            self.use_interpolated_nlsfs = false;
            self.nlsf_msvq_survivors = 2;
            self.warping_q16 = 0;
        } else if complexity < 2 {
            self.pitch_estimation_complexity = PitchComplexity::Mid;
            self.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 8;
            self.shaping_lpc_order = 14;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 1;
            self.use_interpolated_nlsfs = false;
            self.nlsf_msvq_survivors = 3;
            self.warping_q16 = 0;
        } else if complexity < 3 {
            self.pitch_estimation_complexity = PitchComplexity::Min;
            self.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 6;
            self.shaping_lpc_order = 12;
            self.la_shape = 3 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = false;
            self.nlsf_msvq_survivors = 2;
            self.warping_q16 = 0;
        } else if complexity < 4 {
            self.pitch_estimation_complexity = PitchComplexity::Mid;
            self.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 8;
            self.shaping_lpc_order = 14;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = false;
            self.nlsf_msvq_survivors = 4;
            self.warping_q16 = 0;
        } else if complexity < 6 {
            self.pitch_estimation_complexity = PitchComplexity::Mid;
            self.pitch_estimation_threshold_q16 = (0.74f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 10;
            self.shaping_lpc_order = 16;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 2;
            self.use_interpolated_nlsfs = true;
            self.nlsf_msvq_survivors = 6;
            self.warping_q16 = self.fs_khz as i32
                * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        } else if complexity < 8 {
            self.pitch_estimation_complexity = PitchComplexity::Mid;
            self.pitch_estimation_threshold_q16 = (0.72f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 12;
            self.shaping_lpc_order = 20;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = 3;
            self.use_interpolated_nlsfs = true;
            self.nlsf_msvq_survivors = 8;
            self.warping_q16 = self.fs_khz as i32
                * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        } else {
            self.pitch_estimation_complexity = PitchComplexity::Max;
            self.pitch_estimation_threshold_q16 = (0.7f64 * f64::from((1) << 16) + 0.5f64) as i32;
            self.pitch_estimation_lpc_order = 16;
            self.shaping_lpc_order = 24;
            self.la_shape = 5 * self.fs_khz;
            self.n_states_delayed_decision = MAX_DEL_DEC_STATES;
            self.use_interpolated_nlsfs = true;
            self.nlsf_msvq_survivors = 16;
            self.warping_q16 = self.fs_khz as i32
                * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
        }
        self.pitch_estimation_lpc_order =
            self.pitch_estimation_lpc_order.min(self.predict_lpc_order);
        self.shape_win_length = SUB_FRAME_LENGTH_MS * self.fs_khz + 2 * self.la_shape;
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
        let lbrr_in_previous_packet = self.lbrr_enabled;
        self.lbrr_enabled = enc_control.lbrr_coded;
        if self.lbrr_enabled {
            if !lbrr_in_previous_packet {
                // The previous packet left no redundancy for this one, so the frames can get more
                // bits and smaller gains. Their redundant copies need a larger increase.
                self.lbrr_gain_increases = 7;
            } else {
                self.lbrr_gain_increases = (7 - smulwb(
                    i32::from(self.packet_loss_perc),
                    (0.2f64 * f64::from(1 << 16) + 0.5f64) as i32,
                ))
                .max(3);
            }
        }
    }

    /// Upstream C: silk/control_audio_bandwidth.c:silk_control_audio_bandwidth
    fn control_audio_bandwidth(&mut self, enc_control: &mut EncoderControl) -> usize {
        let mut fs_khz: usize;
        let mut orig_khz: usize;
        let mut fs_hz: u32;
        orig_khz = self.fs_khz;
        if orig_khz == 0 {
            // A prefill resets the rate, and saves it here to continue a bandwidth transition.
            orig_khz = self.low_pass.saved_fs_khz;
        }
        fs_khz = orig_khz;
        fs_hz = fs_khz as u32 * 1000;
        if fs_hz == 0 {
            fs_hz = if self.desired_internal_fs_hz < self.api_fs_hz {
                self.desired_internal_fs_hz
            } else {
                self.api_fs_hz
            };
            fs_khz = fs_hz as usize / 1000;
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
            fs_khz = fs_hz as usize / 1000;
        } else {
            if self.low_pass.transition_frame_no >= TRANSITION_FRAMES as i32 {
                self.low_pass.mode = 0;
            }
            if self.allow_bandwidth_switch || enc_control.opus_can_switch {
                if orig_khz as u32 * 1000 > self.desired_internal_fs_hz {
                    if self.low_pass.mode == 0 {
                        self.low_pass.transition_frame_no = TRANSITION_FRAMES as i32;
                        self.low_pass.in_lp_state.fill(0);
                    }
                    if enc_control.opus_can_switch {
                        self.low_pass.mode = 0;
                        fs_khz = if orig_khz == 16 { 12 } else { 8 };
                    } else if self.low_pass.transition_frame_no <= 0 {
                        enc_control.switch_ready = true;
                        enc_control.max_bits -=
                            enc_control.max_bits * 5 / (enc_control.payload_size_ms as i32 + 5);
                    } else {
                        self.low_pass.mode = -(2);
                    }
                } else if (orig_khz as u32 * 1000) < self.desired_internal_fs_hz {
                    if enc_control.opus_can_switch {
                        fs_khz = if orig_khz == 8 { 12 } else { 16 };
                        self.low_pass.transition_frame_no = 0;
                        self.low_pass.in_lp_state.fill(0);
                        self.low_pass.mode = 1;
                    } else if self.low_pass.mode == 0 {
                        enc_control.switch_ready = true;
                        enc_control.max_bits -=
                            enc_control.max_bits * 5 / (enc_control.payload_size_ms as i32 + 5);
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

    /// Sets the SNR of the residual quantizer for a target bitrate.
    ///
    /// Upstream C: silk/control_SNR.c:silk_control_SNR
    pub(crate) fn control_snr(&mut self, mut target_rate_bps: i32) {
        self.target_rate_bps = target_rate_bps;
        if self.nb_subfr == 2 {
            target_rate_bps -= 2000 + self.fs_khz as i32 / 16;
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
            allow_bandwidth_switch: false,
            lbrr_prev_last_gain_index: 0,
            prev_signal_type: SignalType::NoVoiceActivity,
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
            use_interpolated_nlsfs: false,
            shaping_lpc_order: 0,
            predict_lpc_order: 0,
            pitch_estimation_complexity: PitchComplexity::Min,
            pitch_estimation_lpc_order: 0,
            pitch_estimation_threshold_q16: 0,
            sum_log_gain_q7: 0,
            nlsf_msvq_survivors: 0,
            first_frame_after_reset: false,
            controlled_since_last_payload: false,
            warping_q16: 0,
            use_cbr: false,
            prefill_flag: false,
            pitch_lag_low_bits_icdf: &[],
            pitch_contour_icdf: &[],
            nlsf_codebook: &NLSF_CB_NB_MB,
            input_quality_bands_q15: [0; 4],
            input_tilt_q15: 0,
            snr_db_q7: 0,
            vad_flags: [false; 3],
            lbrr_flag: false,
            lbrr_flags: [false; 3],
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
            ec_prev_signal_type: SignalType::NoVoiceActivity,
            ec_prev_lag_index: 0,
            resampler_state: Default::default(),
            use_dtx: false,
            in_dtx: false,
            no_speech_counter: 0,
            use_in_band_fec: false,
            lbrr_enabled: false,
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
        channel_nb: usize,
        force_fs_khz: usize,
    ) -> Result<(), SilkError> {
        let mut fs_khz: usize;
        self.common.use_dtx = enc_control.use_dtx;
        self.common.use_cbr = enc_control.use_cbr;
        self.common.api_fs_hz = enc_control.api_sample_rate;
        self.common.max_internal_fs_hz = enc_control.max_internal_sample_rate;
        self.common.min_internal_fs_hz = enc_control.min_internal_sample_rate;
        self.common.desired_internal_fs_hz = enc_control.desired_internal_sample_rate;
        self.common.use_in_band_fec = enc_control.use_in_band_fec;
        self.common.n_channels_api = enc_control.n_channels_api;
        self.common.n_channels_internal = enc_control.n_channels_internal;
        self.common.channel_nb = channel_nb;
        if self.common.controlled_since_last_payload && !self.common.prefill_flag {
            if self.common.api_fs_hz != self.common.prev_api_fs_hz && self.common.fs_khz > 0 {
                self.setup_resamplers(self.common.fs_khz)?;
            }
            return Ok(());
        }
        // No frame of the packet is coded yet, so the rate and the frame size can change.
        fs_khz = self.common.control_audio_bandwidth(enc_control);
        if force_fs_khz != 0 {
            fs_khz = force_fs_khz;
        }
        // As in C, an error does not stop the setup.
        let resamplers = self.setup_resamplers(fs_khz);
        let rates = self.setup_fs(fs_khz, enc_control.payload_size_ms);
        self.common.setup_complexity(enc_control.complexity);
        self.common.packet_loss_perc = enc_control.packet_loss_percentage;
        self.common.setup_lbrr(enc_control);
        self.common.controlled_since_last_payload = true;
        resamplers.and(rates)
    }

    /// Upstream C: silk/control_codec.c:silk_setup_resamplers
    fn setup_resamplers(&mut self, fs_khz: usize) -> Result<(), SilkError> {
        // Two 20 ms frames and the shaping lookahead.
        const MAX_BUF_MS: usize = 2 * MAX_NB_SUBFR * SUB_FRAME_LENGTH_MS + LA_SHAPE_MS;
        let mut result = Ok(());
        if self.common.fs_khz != fs_khz || self.common.prev_api_fs_hz != self.common.api_fs_hz {
            if self.common.fs_khz == 0 {
                result = self.common.resampler_state.init(
                    self.common.api_fs_hz,
                    fs_khz as u32 * 1000,
                    ResamplerUser::Encoder,
                );
            } else {
                let buf_length_ms = ((self.common.nb_subfr * 5) << 1) + LA_SHAPE_MS;
                let old_buf_samples = buf_length_ms * self.common.fs_khz;
                let new_buf_samples = buf_length_ms * fs_khz;
                let vla = if old_buf_samples > new_buf_samples {
                    old_buf_samples
                } else {
                    new_buf_samples
                };
                let mut x_buf_fix = [0i16; MAX_BUF_MS * MAX_FS_KHZ];
                let x_buf_fix = &mut x_buf_fix[..vla];
                float2short_array(
                    &mut x_buf_fix[..old_buf_samples],
                    &self.x_buf[..old_buf_samples],
                );

                /* Initialize resampler for temporary resampling of x_buf data to api_fs_hz */
                let mut temp_resampler_state = ResamplerState::default();
                let upsampler = temp_resampler_state.init(
                    self.common.fs_khz as u32 * 1000,
                    self.common.api_fs_hz,
                    ResamplerUser::Decoder,
                );

                /* Calculate number of samples to temporarily upsample */
                let api_buf_samples = buf_length_ms * (self.common.api_fs_hz as usize / 1000);

                /* Temporary resampling of x_buf data to api_fs_hz */
                let mut x_buf_api_fs_hz = [0i16; MAX_BUF_MS * MAX_API_FS_KHZ];
                let x_buf_api_fs_hz = &mut x_buf_api_fs_hz[..api_buf_samples];
                temp_resampler_state.resample(x_buf_api_fs_hz, &x_buf_fix[..old_buf_samples]);
                let downsampler = self.common.resampler_state.init(
                    self.common.api_fs_hz,
                    fs_khz as u32 * 1000,
                    ResamplerUser::Encoder,
                );
                result = upsampler.and(downsampler);
                self.common
                    .resampler_state
                    .resample(x_buf_fix, &x_buf_api_fs_hz[..api_buf_samples]);
                short2float_array(
                    &mut self.x_buf[..new_buf_samples],
                    &x_buf_fix[..new_buf_samples],
                );
            }
        }
        self.common.prev_api_fs_hz = self.common.api_fs_hz;
        result
    }

    /// Upstream C: silk/control_codec.c:silk_setup_fs
    fn setup_fs(&mut self, fs_khz: usize, packet_size_ms: u32) -> Result<(), SilkError> {
        let mut result = Ok(());
        if packet_size_ms != self.common.packet_size_ms {
            if packet_size_ms != 10
                && packet_size_ms != 20
                && packet_size_ms != 40
                && packet_size_ms != 60
            {
                result = Err(SilkError::PacketDuration);
            }
            if packet_size_ms <= 10 {
                self.common.n_frames_per_packet = 1;
                self.common.nb_subfr = if packet_size_ms == 10 { 2 } else { 1 };
                self.common.frame_length = packet_size_ms as usize * fs_khz;
                self.common.pitch_lpc_win_length = (10 + (2 << 1)) * fs_khz;
                if self.common.fs_khz == 8 {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_NB_ICDF;
                } else {
                    self.common.pitch_contour_icdf = &PITCH_CONTOUR_10_MS_ICDF;
                }
            } else {
                self.common.n_frames_per_packet = packet_size_ms as usize / (5 * 4);
                self.common.nb_subfr = MAX_NB_SUBFR;
                self.common.frame_length = 20 * fs_khz;
                self.common.pitch_lpc_win_length = (20 + (2 << 1)) * fs_khz;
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
            self.common.first_frame_after_reset = true;
            self.shape.last_gain_index = 10;
            self.common.nsq.lag_prev = 100;
            self.common.nsq.prev_gain_q16 = 65536;
            self.common.prev_signal_type = SignalType::NoVoiceActivity;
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
                self.common.predict_lpc_order = MIN_LPC_ORDER;
                self.common.nlsf_codebook = &NLSF_CB_NB_MB;
            } else {
                self.common.predict_lpc_order = MAX_LPC_ORDER;
                self.common.nlsf_codebook = &NLSF_CB_WB;
            }
            self.common.subfr_length = SUB_FRAME_LENGTH_MS * fs_khz;
            self.common.frame_length = self.common.subfr_length * self.common.nb_subfr;
            self.common.ltp_mem_length = 20 * fs_khz;
            self.common.la_pitch = 2 * fs_khz;
            self.common.max_pitch_lag = 18 * fs_khz;
            if self.common.nb_subfr == MAX_NB_SUBFR {
                self.common.pitch_lpc_win_length = (20 + (2 << 1)) * fs_khz;
            } else {
                self.common.pitch_lpc_win_length = (10 + (2 << 1)) * fs_khz;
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
        result
    }

    /// Upstream C: silk/init_encoder.c:silk_init_encoder
    pub(crate) fn reset(&mut self, arch: Arch) {
        *self = Default::default();
        self.common.arch = arch;
        self.common.variable_hp_smth1_q15 =
            (lin2log((f64::from(VARIABLE_HP_MIN_CUTOFF_HZ * (1 << 16)) + 0.5f64) as i32)
                - (16 << 7))
                << 8;
        self.common.variable_hp_smth2_q15 = self.common.variable_hp_smth1_q15;
        self.common.first_frame_after_reset = true;
        self.common.vad.reset();
    }
}
