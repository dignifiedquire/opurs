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
        encoder::silk_EncControlStruct,
        errors::{SILK_ENC_PACKET_SIZE_NOT_SUPPORTED, SILK_NO_ERROR},
        fixed_point::silk_lin2log,
        float::{
            encoder_state::silk_encoder_state_FLP,
            math::{silk_float2short_array, silk_short2float_array},
        },
        indices::{SILK_UNIFORM4_ICDF, SILK_UNIFORM6_ICDF, SILK_UNIFORM8_ICDF, SideInfoIndices},
        nlsf_codebook::silk_NLSF_CB_struct,
        nlsf_tables::{SILK_NLSF_CB_NB_MB, SILK_NLSF_CB_WB},
        nsq::{NsqConfig, silk_nsq_state},
        pitch_lags::{
            SILK_PE_MAX_COMPLEX, SILK_PE_MID_COMPLEX, SILK_PE_MIN_COMPLEX,
            SILK_PITCH_CONTOUR_10_MS_ICDF, SILK_PITCH_CONTOUR_10_MS_NB_ICDF,
            SILK_PITCH_CONTOUR_ICDF, SILK_PITCH_CONTOUR_NB_ICDF,
        },
        resampler::{ResamplerState, silk_resampler, silk_resampler_init},
        tuning_parameters::{VARIABLE_HP_MIN_CUTOFF_HZ, WARPING_MULTIPLIER},
        vad::{silk_VAD_state, silk_vad_init},
        variable_cutoff::silk_LP_state,
    },
};

/* These tables hold SNR values divided by 21 (so they fit in 8 bits)
for different target bitrates spaced at 400 bps interval. The first
10 values are omitted (0-4 kb/s) because they're all zeros.
These tables were obtained by running different SNRs through the
encoder and measuring the active bitrate. */
const SILK_TARGETRATE_NB_21: [u8; 107] = [
    0, 15, 39, 52, 61, 68, 74, 79, 84, 88, 92, 95, 99, 102, 105, 108, 111, 114, 117, 119, 122, 124,
    126, 129, 131, 133, 135, 137, 139, 142, 143, 145, 147, 149, 151, 153, 155, 157, 158, 160, 162,
    163, 165, 167, 168, 170, 171, 173, 174, 176, 177, 179, 180, 182, 183, 185, 186, 187, 189, 190,
    192, 193, 194, 196, 197, 199, 200, 201, 203, 204, 205, 207, 208, 209, 211, 212, 213, 215, 216,
    217, 219, 220, 221, 223, 224, 225, 227, 228, 230, 231, 232, 234, 235, 236, 238, 239, 241, 242,
    243, 245, 246, 248, 249, 250, 252, 253, 255,
];

const SILK_TARGETRATE_MB_21: [u8; 155] = [
    0, 0, 28, 43, 52, 59, 65, 70, 74, 78, 81, 85, 87, 90, 93, 95, 98, 100, 102, 105, 107, 109, 111,
    113, 115, 116, 118, 120, 122, 123, 125, 127, 128, 130, 131, 133, 134, 136, 137, 138, 140, 141,
    143, 144, 145, 147, 148, 149, 151, 152, 153, 154, 156, 157, 158, 159, 160, 162, 163, 164, 165,
    166, 167, 168, 169, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185,
    186, 187, 188, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
    203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 214, 215, 216, 217, 218, 219, 220,
    221, 222, 223, 224, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 236, 237,
    238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
];

const SILK_TARGETRATE_WB_21: [u8; 191] = [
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
pub(crate) struct silk_encoder_state {
    #[debug(skip)]
    pub in_hp_state: [i32; 2],
    pub variable_hp_smth1_q15: i32,
    pub variable_hp_smth2_q15: i32,
    pub s_lp: silk_LP_state,
    pub s_vad: silk_VAD_state,
    pub s_nsq: silk_nsq_state,
    #[debug(skip)]
    pub prev_nlsfq_q15: [i16; 16],
    pub speech_activity_q8: i32,
    pub allow_bandwidth_switch: i32,
    pub lbrrprev_last_gain_index: i8,
    pub prev_signal_type: i8,
    pub prev_lag: i32,
    pub pitch_lpc_win_length: i32,
    pub max_pitch_lag: i32,
    pub api_fs_hz: i32,
    pub prev_api_fs_hz: i32,
    pub max_internal_fs_hz: i32,
    pub min_internal_fs_hz: i32,
    pub desired_internal_fs_hz: i32,
    pub fs_k_hz: i32,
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
    pub shaping_lpcorder: i32,
    pub predict_lpcorder: i32,
    pub pitch_estimation_complexity: i32,
    pub pitch_estimation_lpcorder: i32,
    pub pitch_estimation_threshold_q16: i32,
    pub sum_log_gain_q7: i32,
    pub nlsf_msvq_survivors: i32,
    pub first_frame_after_reset: i32,
    pub controlled_since_last_payload: i32,
    pub warping_q16: i32,
    pub use_cbr: i32,
    pub prefill_flag: i32,
    #[debug(skip)]
    pub pitch_lag_low_bits_i_cdf: &'static [u8],
    #[debug(skip)]
    pub pitch_contour_i_cdf: &'static [u8],
    pub ps_nlsf_cb: &'static silk_NLSF_CB_struct,
    pub input_quality_bands_q15: [i32; 4],
    pub input_tilt_q15: i32,
    pub snr_d_b_q7: i32,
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

impl silk_encoder_state {
    /// Extract the read-only config fields needed by the NSQ pipeline.
    #[must_use]
    pub(crate) fn nsq_config(&self) -> NsqConfig {
        NsqConfig {
            nb_subfr: self.nb_subfr,
            frame_length: self.frame_length,
            subfr_length: self.subfr_length,
            ltp_mem_length: self.ltp_mem_length,
            predict_lpcorder: self.predict_lpcorder,
            shaping_lpcorder: self.shaping_lpcorder,
            n_states_delayed_decision: self.n_states_delayed_decision,
            warping_q16: self.warping_q16,
            arch: self.arch,
        }
    }
}

impl Default for silk_encoder_state {
    fn default() -> Self {
        Self {
            in_hp_state: [0; 2],
            variable_hp_smth1_q15: 0,
            variable_hp_smth2_q15: 0,
            s_lp: Default::default(),
            s_vad: Default::default(),
            s_nsq: Default::default(),
            prev_nlsfq_q15: [0; 16],
            speech_activity_q8: 0,
            allow_bandwidth_switch: 0,
            lbrrprev_last_gain_index: 0,
            prev_signal_type: 0,
            prev_lag: 0,
            pitch_lpc_win_length: 0,
            max_pitch_lag: 0,
            api_fs_hz: 0,
            prev_api_fs_hz: 0,
            max_internal_fs_hz: 0,
            min_internal_fs_hz: 0,
            desired_internal_fs_hz: 0,
            fs_k_hz: 0,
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
            shaping_lpcorder: 0,
            predict_lpcorder: 0,
            pitch_estimation_complexity: 0,
            pitch_estimation_lpcorder: 0,
            pitch_estimation_threshold_q16: 0,
            sum_log_gain_q7: 0,
            nlsf_msvq_survivors: 0,
            first_frame_after_reset: 0,
            controlled_since_last_payload: 0,
            warping_q16: 0,
            use_cbr: 0,
            prefill_flag: 0,
            pitch_lag_low_bits_i_cdf: &[],
            pitch_contour_i_cdf: &[],
            ps_nlsf_cb: &SILK_NLSF_CB_NB_MB,
            input_quality_bands_q15: [0; 4],
            input_tilt_q15: 0,
            snr_d_b_q7: 0,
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

/// Upstream C: silk/control_codec.c:silk_control_encoder
pub(crate) fn silk_control_encoder(
    ps_enc: &mut silk_encoder_state_FLP,
    enc_control: &mut silk_EncControlStruct,
    allow_bw_switch: i32,
    channel_nb: i32,
    force_fs_k_hz: i32,
) -> i32 {
    let mut fs_k_hz: i32;
    let mut ret: i32 = 0;
    ps_enc.s_cmn.use_dtx = enc_control.use_dtx;
    ps_enc.s_cmn.use_cbr = enc_control.use_cbr;
    ps_enc.s_cmn.api_fs_hz = enc_control.api_sample_rate;
    ps_enc.s_cmn.max_internal_fs_hz = enc_control.max_internal_sample_rate;
    ps_enc.s_cmn.min_internal_fs_hz = enc_control.min_internal_sample_rate;
    ps_enc.s_cmn.desired_internal_fs_hz = enc_control.desired_internal_sample_rate;
    ps_enc.s_cmn.use_in_band_fec = enc_control.use_in_band_fec;
    ps_enc.s_cmn.n_channels_api = enc_control.n_channels_api;
    ps_enc.s_cmn.n_channels_internal = enc_control.n_channels_internal;
    ps_enc.s_cmn.allow_bandwidth_switch = allow_bw_switch;
    ps_enc.s_cmn.channel_nb = channel_nb;
    if ps_enc.s_cmn.controlled_since_last_payload != 0 && ps_enc.s_cmn.prefill_flag == 0 {
        if ps_enc.s_cmn.api_fs_hz != ps_enc.s_cmn.prev_api_fs_hz && ps_enc.s_cmn.fs_k_hz > 0 {
            ret += silk_setup_resamplers(ps_enc, ps_enc.s_cmn.fs_k_hz);
        }
        return ret;
    }
    fs_k_hz = silk_control_audio_bandwidth(&mut ps_enc.s_cmn, enc_control);
    if force_fs_k_hz != 0 {
        fs_k_hz = force_fs_k_hz;
    }
    ret += silk_setup_resamplers(ps_enc, fs_k_hz);
    ret += silk_setup_fs(ps_enc, fs_k_hz, enc_control.payload_size_ms);
    silk_setup_complexity(&mut ps_enc.s_cmn, enc_control.complexity);
    ps_enc.s_cmn.packet_loss_perc = enc_control.packet_loss_percentage;
    silk_setup_lbrr(&mut ps_enc.s_cmn, enc_control);
    ps_enc.s_cmn.controlled_since_last_payload = 1;
    ret
}

/// Upstream C: silk/control_codec.c:silk_setup_resamplers
fn silk_setup_resamplers(ps_enc: &mut silk_encoder_state_FLP, fs_k_hz: i32) -> i32 {
    // Two 20 ms frames and the shaping lookahead.
    const MAX_BUF_MS: usize = 2 * MAX_NB_SUBFR * SUB_FRAME_LENGTH_MS + LA_SHAPE_MS as usize;
    let mut ret: i32 = SILK_NO_ERROR;
    if ps_enc.s_cmn.fs_k_hz != fs_k_hz || ps_enc.s_cmn.prev_api_fs_hz != ps_enc.s_cmn.api_fs_hz {
        if ps_enc.s_cmn.fs_k_hz == 0 {
            ret += silk_resampler_init(
                &mut ps_enc.s_cmn.resampler_state,
                ps_enc.s_cmn.api_fs_hz,
                fs_k_hz * 1000,
                1,
            );
        } else {
            let buf_length_ms: i32 =
                (((ps_enc.s_cmn.nb_subfr * 5) as u32) << 1) as i32 + LA_SHAPE_MS;
            let old_buf_samples: i32 = buf_length_ms * ps_enc.s_cmn.fs_k_hz;
            let new_buf_samples: i32 = buf_length_ms * fs_k_hz;
            let vla = (if old_buf_samples > new_buf_samples {
                old_buf_samples
            } else {
                new_buf_samples
            }) as usize;
            let mut x_buf_fix = [0i16; MAX_BUF_MS * MAX_FS_KHZ];
            let x_buf_fix = &mut x_buf_fix[..vla];
            silk_float2short_array(
                &mut x_buf_fix[..old_buf_samples as usize],
                &ps_enc.x_buf[..old_buf_samples as usize],
            );

            /* Initialize resampler for temporary resampling of x_buf data to api_fs_hz */
            let mut temp_resampler_state = ResamplerState::default();
            ret += silk_resampler_init(
                &mut temp_resampler_state,
                i32::from(ps_enc.s_cmn.fs_k_hz as i16) * 1000,
                ps_enc.s_cmn.api_fs_hz,
                0,
            );

            /* Calculate number of samples to temporarily upsample */
            let api_buf_samples: i32 = buf_length_ms * (ps_enc.s_cmn.api_fs_hz / 1000);

            /* Temporary resampling of x_buf data to api_fs_hz */
            let mut x_buf_api_fs_hz = [0i16; MAX_BUF_MS * MAX_API_FS_KHZ as usize];
            let x_buf_api_fs_hz = &mut x_buf_api_fs_hz[..api_buf_samples as usize];
            silk_resampler(
                &mut temp_resampler_state,
                x_buf_api_fs_hz,
                &x_buf_fix[..old_buf_samples as usize],
            );
            ret += silk_resampler_init(
                &mut ps_enc.s_cmn.resampler_state,
                ps_enc.s_cmn.api_fs_hz,
                i32::from(fs_k_hz as i16) * 1000,
                1,
            );
            silk_resampler(
                &mut ps_enc.s_cmn.resampler_state,
                x_buf_fix,
                &x_buf_api_fs_hz[..api_buf_samples as usize],
            );
            silk_short2float_array(
                &mut ps_enc.x_buf[..new_buf_samples as usize],
                &x_buf_fix[..new_buf_samples as usize],
            );
        }
    }
    ps_enc.s_cmn.prev_api_fs_hz = ps_enc.s_cmn.api_fs_hz;
    ret
}

/// Upstream C: silk/control_codec.c:silk_setup_fs
fn silk_setup_fs(ps_enc: &mut silk_encoder_state_FLP, fs_k_hz: i32, packet_size_ms: i32) -> i32 {
    let mut ret: i32 = SILK_NO_ERROR;
    if packet_size_ms != ps_enc.s_cmn.packet_size_ms {
        if packet_size_ms != 10
            && packet_size_ms != 20
            && packet_size_ms != 40
            && packet_size_ms != 60
        {
            ret = SILK_ENC_PACKET_SIZE_NOT_SUPPORTED;
        }
        if packet_size_ms <= 10 {
            ps_enc.s_cmn.n_frames_per_packet = 1;
            ps_enc.s_cmn.nb_subfr = if packet_size_ms == 10 { 2 } else { 1 };
            ps_enc.s_cmn.frame_length = packet_size_ms as usize * fs_k_hz as usize;
            ps_enc.s_cmn.pitch_lpc_win_length =
                i32::from((10 + ((2) << 1)) as i16) * i32::from(fs_k_hz as i16);
            if ps_enc.s_cmn.fs_k_hz == 8 {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_NB_ICDF;
            } else {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_ICDF;
            }
        } else {
            ps_enc.s_cmn.n_frames_per_packet = packet_size_ms / (5 * 4);
            ps_enc.s_cmn.nb_subfr = MAX_NB_SUBFR;
            ps_enc.s_cmn.frame_length = 20 * fs_k_hz as usize;
            ps_enc.s_cmn.pitch_lpc_win_length =
                i32::from((20 + ((2) << 1)) as i16) * i32::from(fs_k_hz as i16);
            if ps_enc.s_cmn.fs_k_hz == 8 {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_NB_ICDF;
            } else {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_ICDF;
            }
        }
        ps_enc.s_cmn.packet_size_ms = packet_size_ms;
        ps_enc.s_cmn.target_rate_bps = 0;
    }
    debug_assert!(fs_k_hz == 8 || fs_k_hz == 12 || fs_k_hz == 16);
    debug_assert!(ps_enc.s_cmn.nb_subfr == 2 || ps_enc.s_cmn.nb_subfr == 4);
    if ps_enc.s_cmn.fs_k_hz != fs_k_hz {
        ps_enc.s_shape = Default::default();
        ps_enc.s_cmn.s_nsq = Default::default();
        ps_enc.s_cmn.prev_nlsfq_q15.fill(0);
        ps_enc.s_cmn.s_lp.in_lp_state.fill(0);
        ps_enc.s_cmn.input_buf_ix = 0;
        ps_enc.s_cmn.n_frames_encoded = 0;
        ps_enc.s_cmn.target_rate_bps = 0;
        ps_enc.s_cmn.prev_lag = 100;
        ps_enc.s_cmn.first_frame_after_reset = 1;
        ps_enc.s_shape.last_gain_index = 10;
        ps_enc.s_cmn.s_nsq.lag_prev = 100;
        ps_enc.s_cmn.s_nsq.prev_gain_q16 = 65536;
        ps_enc.s_cmn.prev_signal_type = TYPE_NO_VOICE_ACTIVITY as i8;
        ps_enc.s_cmn.fs_k_hz = fs_k_hz;
        if ps_enc.s_cmn.fs_k_hz == 8 {
            if ps_enc.s_cmn.nb_subfr == MAX_NB_SUBFR {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_NB_ICDF;
            } else {
                ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_NB_ICDF;
            }
        } else if ps_enc.s_cmn.nb_subfr == MAX_NB_SUBFR {
            ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_ICDF;
        } else {
            ps_enc.s_cmn.pitch_contour_i_cdf = &SILK_PITCH_CONTOUR_10_MS_ICDF;
        }
        if ps_enc.s_cmn.fs_k_hz == 8 || ps_enc.s_cmn.fs_k_hz == 12 {
            ps_enc.s_cmn.predict_lpcorder = MIN_LPC_ORDER as i32;
            ps_enc.s_cmn.ps_nlsf_cb = &SILK_NLSF_CB_NB_MB;
        } else {
            ps_enc.s_cmn.predict_lpcorder = MAX_LPC_ORDER as i32;
            ps_enc.s_cmn.ps_nlsf_cb = &SILK_NLSF_CB_WB;
        }
        ps_enc.s_cmn.subfr_length = SUB_FRAME_LENGTH_MS * fs_k_hz as usize;
        ps_enc.s_cmn.frame_length = ps_enc.s_cmn.subfr_length * ps_enc.s_cmn.nb_subfr;
        ps_enc.s_cmn.ltp_mem_length = 20 * fs_k_hz as usize;
        ps_enc.s_cmn.la_pitch = 2 * i32::from(fs_k_hz as i16);
        ps_enc.s_cmn.max_pitch_lag = 18 * i32::from(fs_k_hz as i16);
        if ps_enc.s_cmn.nb_subfr == MAX_NB_SUBFR {
            ps_enc.s_cmn.pitch_lpc_win_length =
                i32::from((20 + ((2) << 1)) as i16) * i32::from(fs_k_hz as i16);
        } else {
            ps_enc.s_cmn.pitch_lpc_win_length =
                i32::from((10 + ((2) << 1)) as i16) * i32::from(fs_k_hz as i16);
        }
        if ps_enc.s_cmn.fs_k_hz == 16 {
            ps_enc.s_cmn.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM8_ICDF;
        } else if ps_enc.s_cmn.fs_k_hz == 12 {
            ps_enc.s_cmn.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM6_ICDF;
        } else {
            ps_enc.s_cmn.pitch_lag_low_bits_i_cdf = &SILK_UNIFORM4_ICDF;
        }
    }
    debug_assert!(ps_enc.s_cmn.subfr_length * ps_enc.s_cmn.nb_subfr == ps_enc.s_cmn.frame_length);
    ret
}

/// Upstream C: silk/control_codec.c:silk_setup_complexity
fn silk_setup_complexity(ps_enc_c: &mut silk_encoder_state, complexity: i32) {
    debug_assert!((0..=10).contains(&complexity));
    if complexity < 1 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MIN_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 6;
        ps_enc_c.shaping_lpcorder = 12;
        ps_enc_c.la_shape = 3 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 1;
        ps_enc_c.use_interpolated_nlsfs = 0;
        ps_enc_c.nlsf_msvq_survivors = 2;
        ps_enc_c.warping_q16 = 0;
    } else if complexity < 2 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MID_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 8;
        ps_enc_c.shaping_lpcorder = 14;
        ps_enc_c.la_shape = 5 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 1;
        ps_enc_c.use_interpolated_nlsfs = 0;
        ps_enc_c.nlsf_msvq_survivors = 3;
        ps_enc_c.warping_q16 = 0;
    } else if complexity < 3 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MIN_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.8f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 6;
        ps_enc_c.shaping_lpcorder = 12;
        ps_enc_c.la_shape = 3 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 2;
        ps_enc_c.use_interpolated_nlsfs = 0;
        ps_enc_c.nlsf_msvq_survivors = 2;
        ps_enc_c.warping_q16 = 0;
    } else if complexity < 4 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MID_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.76f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 8;
        ps_enc_c.shaping_lpcorder = 14;
        ps_enc_c.la_shape = 5 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 2;
        ps_enc_c.use_interpolated_nlsfs = 0;
        ps_enc_c.nlsf_msvq_survivors = 4;
        ps_enc_c.warping_q16 = 0;
    } else if complexity < 6 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MID_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.74f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 10;
        ps_enc_c.shaping_lpcorder = 16;
        ps_enc_c.la_shape = 5 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 2;
        ps_enc_c.use_interpolated_nlsfs = 1;
        ps_enc_c.nlsf_msvq_survivors = 6;
        ps_enc_c.warping_q16 =
            ps_enc_c.fs_k_hz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
    } else if complexity < 8 {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MID_COMPLEX;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.72f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 12;
        ps_enc_c.shaping_lpcorder = 20;
        ps_enc_c.la_shape = 5 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = 3;
        ps_enc_c.use_interpolated_nlsfs = 1;
        ps_enc_c.nlsf_msvq_survivors = 8;
        ps_enc_c.warping_q16 =
            ps_enc_c.fs_k_hz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
    } else {
        ps_enc_c.pitch_estimation_complexity = SILK_PE_MAX_COMPLEX as i32;
        ps_enc_c.pitch_estimation_threshold_q16 = (0.7f64 * f64::from((1) << 16) + 0.5f64) as i32;
        ps_enc_c.pitch_estimation_lpcorder = 16;
        ps_enc_c.shaping_lpcorder = 24;
        ps_enc_c.la_shape = 5 * ps_enc_c.fs_k_hz;
        ps_enc_c.n_states_delayed_decision = MAX_DEL_DEC_STATES;
        ps_enc_c.use_interpolated_nlsfs = 1;
        ps_enc_c.nlsf_msvq_survivors = 16;
        ps_enc_c.warping_q16 =
            ps_enc_c.fs_k_hz * (f64::from(WARPING_MULTIPLIER * ((1) << 16) as f32) + 0.5f64) as i32;
    }
    ps_enc_c.pitch_estimation_lpcorder = ps_enc_c
        .pitch_estimation_lpcorder
        .min(ps_enc_c.predict_lpcorder);
    ps_enc_c.shape_win_length =
        SUB_FRAME_LENGTH_MS as i32 * ps_enc_c.fs_k_hz + 2 * ps_enc_c.la_shape;
    ps_enc_c.complexity = complexity;
    debug_assert!(ps_enc_c.pitch_estimation_lpcorder <= 16);
    debug_assert!(ps_enc_c.shaping_lpcorder <= 24);
    debug_assert!(ps_enc_c.n_states_delayed_decision <= 4);
    debug_assert!(ps_enc_c.warping_q16 <= 32767);
    debug_assert!(ps_enc_c.la_shape <= 5 * 16);
    debug_assert!(ps_enc_c.shape_win_length <= 15 * 16);
}

/// Upstream C: silk/control_codec.c:silk_setup_LBRR
#[inline]
fn silk_setup_lbrr(ps_enc_c: &mut silk_encoder_state, enc_control: &silk_EncControlStruct) {
    let lbrr_in_previous_packet: i32 = ps_enc_c.lbrr_enabled;
    ps_enc_c.lbrr_enabled = enc_control.lbrr_coded;
    if ps_enc_c.lbrr_enabled != 0 {
        if lbrr_in_previous_packet == 0 {
            ps_enc_c.lbrr_gain_increases = 7;
        } else {
            ps_enc_c.lbrr_gain_increases = (7
                - ((i64::from(ps_enc_c.packet_loss_perc)
                    * i64::from((0.2f64 * f64::from((1) << 16) + 0.5f64) as i32 as i16))
                    >> 16) as i32)
                .max(3);
        }
    }
}

/// Upstream C: silk/control_audio_bandwidth.c:silk_control_audio_bandwidth
fn silk_control_audio_bandwidth(
    ps_enc_c: &mut silk_encoder_state,
    enc_control: &mut silk_EncControlStruct,
) -> i32 {
    let mut fs_k_hz: i32;
    let mut orig_k_hz: i32;
    let mut fs_hz: i32;
    orig_k_hz = ps_enc_c.fs_k_hz;
    if orig_k_hz == 0 {
        orig_k_hz = ps_enc_c.s_lp.saved_fs_k_hz;
    }
    fs_k_hz = orig_k_hz;
    fs_hz = i32::from(fs_k_hz as i16) * 1000;
    if fs_hz == 0 {
        fs_hz = if ps_enc_c.desired_internal_fs_hz < ps_enc_c.api_fs_hz {
            ps_enc_c.desired_internal_fs_hz
        } else {
            ps_enc_c.api_fs_hz
        };
        fs_k_hz = fs_hz / 1000;
    } else if fs_hz > ps_enc_c.api_fs_hz
        || fs_hz > ps_enc_c.max_internal_fs_hz
        || fs_hz < ps_enc_c.min_internal_fs_hz
    {
        fs_hz = ps_enc_c.api_fs_hz;
        fs_hz = if fs_hz < ps_enc_c.max_internal_fs_hz {
            fs_hz
        } else {
            ps_enc_c.max_internal_fs_hz
        };
        fs_hz = if fs_hz > ps_enc_c.min_internal_fs_hz {
            fs_hz
        } else {
            ps_enc_c.min_internal_fs_hz
        };
        fs_k_hz = fs_hz / 1000;
    } else {
        if ps_enc_c.s_lp.transition_frame_no >= TRANSITION_FRAMES as i32 {
            ps_enc_c.s_lp.mode = 0;
        }
        if ps_enc_c.allow_bandwidth_switch != 0 || enc_control.opus_can_switch != 0 {
            if i32::from(orig_k_hz as i16) * 1000 > ps_enc_c.desired_internal_fs_hz {
                if ps_enc_c.s_lp.mode == 0 {
                    ps_enc_c.s_lp.transition_frame_no = TRANSITION_FRAMES as i32;
                    ps_enc_c.s_lp.in_lp_state.fill(0);
                }
                if enc_control.opus_can_switch != 0 {
                    ps_enc_c.s_lp.mode = 0;
                    fs_k_hz = if orig_k_hz == 16 { 12 } else { 8 };
                } else if ps_enc_c.s_lp.transition_frame_no <= 0 {
                    enc_control.switch_ready = 1;
                    enc_control.max_bits -=
                        enc_control.max_bits * 5 / (enc_control.payload_size_ms + 5);
                } else {
                    ps_enc_c.s_lp.mode = -(2);
                }
            } else if (i32::from(orig_k_hz as i16) * 1000) < ps_enc_c.desired_internal_fs_hz {
                if enc_control.opus_can_switch != 0 {
                    fs_k_hz = if orig_k_hz == 8 { 12 } else { 16 };
                    ps_enc_c.s_lp.transition_frame_no = 0;
                    ps_enc_c.s_lp.in_lp_state.fill(0);
                    ps_enc_c.s_lp.mode = 1;
                } else if ps_enc_c.s_lp.mode == 0 {
                    enc_control.switch_ready = 1;
                    enc_control.max_bits -=
                        enc_control.max_bits * 5 / (enc_control.payload_size_ms + 5);
                } else {
                    ps_enc_c.s_lp.mode = 1;
                }
            } else if ps_enc_c.s_lp.mode < 0 {
                ps_enc_c.s_lp.mode = 1;
            }
        }
    }
    fs_k_hz
}

///
/// Control SNR of residual quantizer
///
/// ps_enc_c         I/O  Pointer to Silk encoder state
/// target_rate_bps I    Target max bitrate (bps)
/// Upstream C: silk/control_SNR.c:silk_control_SNR
pub(crate) fn silk_control_snr(ps_enc_c: &mut silk_encoder_state, mut target_rate_bps: i32) {
    ps_enc_c.target_rate_bps = target_rate_bps;
    if ps_enc_c.nb_subfr == 2 {
        target_rate_bps -= 2000 + ps_enc_c.fs_k_hz / 16;
    }
    let snr_table: &[u8] = if ps_enc_c.fs_k_hz == 8 {
        &SILK_TARGETRATE_NB_21
    } else if ps_enc_c.fs_k_hz == 12 {
        &SILK_TARGETRATE_MB_21
    } else {
        &SILK_TARGETRATE_WB_21
    };
    let id = (target_rate_bps + 200) / 400;
    let id = (id - 10).min(snr_table.len() as i32 - 1);
    if id <= 0 {
        ps_enc_c.snr_d_b_q7 = 0;
    } else {
        ps_enc_c.snr_d_b_q7 = i32::from(snr_table[id as usize]) * 21;
    }
}

/// Upstream C: silk/init_encoder.c:silk_init_encoder
pub(crate) fn silk_init_encoder(ps_enc: &mut silk_encoder_state_FLP, arch: Arch) {
    *ps_enc = Default::default();
    ps_enc.s_cmn.arch = arch;
    ps_enc.s_cmn.variable_hp_smth1_q15 =
        (((silk_lin2log((f64::from(VARIABLE_HP_MIN_CUTOFF_HZ * ((1) << 16)) + 0.5f64) as i32)
            - ((16) << 7)) as u32)
            << 8) as i32;
    ps_enc.s_cmn.variable_hp_smth2_q15 = ps_enc.s_cmn.variable_hp_smth1_q15;
    ps_enc.s_cmn.first_frame_after_reset = 1;
    silk_vad_init(&mut ps_enc.s_cmn.s_vad);
}
