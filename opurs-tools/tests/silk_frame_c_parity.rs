#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{ffi::c_void, mem, ops::Range};

use libopus_sys::silk_warped_autocorrelation_FLP;
use opurs::{
    RateControl,
    internals::{
        RangeCoder, detect_arch,
        frame_analysis::{
            CodingMode, EncoderControl, EncoderFrameParams, EncoderState, OpusActivity,
            short2float_array,
        },
        hot_functions::warped_autocorrelation,
        select_arch,
    },
};
use opurs_tools::parity;
use proptest::{prelude::*, test_runner::TestCaseError};
use test_common::{
    TestRng,
    fields::Fields,
    sound::{Sound, SoundRenderer, sound},
};

/// The settings that `opurs_silk_read_settings` copies, in its order.
const SETTINGS: [&str; 37] = [
    "fs_khz",
    "nb_subfr",
    "frame_length",
    "subfr_length",
    "ltp_mem_length",
    "la_pitch",
    "la_shape",
    "shape_win_length",
    "pitch_lpc_win_length",
    "packet_size_ms",
    "n_frames_per_packet",
    "complexity",
    "n_states_delayed_decision",
    "use_interpolated_nlsfs",
    "shaping_lpc_order",
    "predict_lpc_order",
    "pitch_estimation_complexity",
    "pitch_estimation_lpc_order",
    "pitch_estimation_threshold_q16",
    "nlsf_msvq_survivors",
    "warping_q16",
    "use_cbr",
    "packet_loss_perc",
    "lbrr_enabled",
    "lbrr_gain_increases",
    "snr_db_q7",
    "target_rate_bps",
    "first_frame_after_reset",
    "prev_lag",
    "prev_signal_type",
    "sum_log_gain_q7",
    "speech_activity_q8",
    "input_tilt_q15",
    "input_quality_bands_q15[0]",
    "input_quality_bands_q15[1]",
    "input_quality_bands_q15[2]",
    "input_quality_bands_q15[3]",
];
/// The longest window of the noise shaping analysis.
// Upstream C: silk/define.h:SHAPE_LPC_WIN_MAX
const SHAPE_LPC_WIN_MAX: usize = 240;
/// Room for the residual of the pitch analysis, the longest history, frame and lookahead.
const RESIDUAL_LEN: usize = 2 * 320 + 32;
/// The lookahead of the noise shaping analysis in ms.
// Upstream C: silk/define.h:LA_SHAPE_MS
const LA_SHAPE_MS: usize = 5;
const LTP_ORDER: usize = 5;
const MAX_PACKET: usize = 1275;

// Upstream C: silk/float/structs_FLP.h:silk_encoder_control_FLP
#[repr(C)]
#[derive(Clone, Copy)]
struct CFrameParams {
    gains: [f32; 4],
    pred_coef: [[f32; 16]; 2],
    ltp_coef: [f32; 20],
    ltp_scale: f32,
    pitch_l: [i32; 4],
    ar: [f32; 96],
    lf_ma_shp: [f32; 4],
    lf_ar_shp: [f32; 4],
    tilt: [f32; 4],
    harm_shape_gain: [f32; 4],
    lambda: f32,
    input_quality: f32,
    coding_quality: f32,
    pred_gain: f32,
    lt_pred_cod_gain: f32,
    res_nrg: [f32; 4],
    gains_unq_q16: [i32; 4],
    last_gain_index_prev: i8,
}

// Upstream C: silk/structs.h:SideInfoIndices
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CIndices {
    gains_indices: [i8; 4],
    ltp_index: [i8; 4],
    nlsf_indices: [i8; 17],
    lag_index: i16,
    contour_index: i8,
    signal_type: i8,
    quant_offset_type: i8,
    nlsf_interp_coef_q2: i8,
    per_index: i8,
    ltp_scale_index: i8,
    seed: i8,
}

// Upstream C: silk/float/structs_FLP.h:silk_shape_state_FLP
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CShape {
    last_gain_index: i8,
    harm_shape_gain_smth: f32,
    tilt_smth: f32,
}

unsafe extern "C" {
    fn opurs_silk_state_size() -> usize;
    fn opurs_silk_control_size() -> usize;
    fn opurs_silk_indices_size() -> usize;
    fn opurs_silk_shape_size() -> usize;
    fn opurs_silk_configure(
        st: *mut c_void,
        fs_khz: i32,
        packet_ms: i32,
        bitrate: i32,
        complexity: i32,
        packet_loss: i32,
        fec: i32,
        cbr: i32,
    ) -> i32;
    fn opurs_silk_read_settings(st: *const c_void, out: *mut i32);
    fn opurs_silk_read_results(
        st: *const c_void,
        indices: *mut CIndices,
        shape: *mut CShape,
        ltp_corr: *mut f32,
        sum_log_gain_q7: *mut i32,
        prev_nlsfq_q15: *mut i16,
    );
    fn opurs_silk_detect_activity(st: *mut c_void, pcm: *const i16, activity: i32);
    fn opurs_silk_fill_x_buf(st: *mut c_void) -> *mut f32;
    fn opurs_silk_encode_frame(
        st: *mut c_void,
        packet: *mut u8,
        capacity: i32,
        cond_coding: i32,
        max_bits: i32,
        cbr: i32,
        range: *mut u32,
    ) -> i32;
    fn silk_init_encoder(st: *mut c_void, arch: i32) -> i32;
    fn silk_find_pitch_lags_FLP(
        st: *mut c_void,
        params: *mut CFrameParams,
        res: *mut f32,
        x: *const f32,
        arch: i32,
    );
    fn silk_noise_shape_analysis_FLP(
        st: *mut c_void,
        params: *mut CFrameParams,
        pitch_res: *const f32,
        x: *const f32,
    );
    fn silk_find_pred_coefs_FLP(
        st: *mut c_void,
        params: *mut CFrameParams,
        res_pitch: *const f32,
        x: *const f32,
        cond_coding: i32,
    );
    fn silk_process_gains_FLP(st: *mut c_void, params: *mut CFrameParams, cond_coding: i32);
}

/// The settings of a packet.
#[derive(Clone, Copy, Debug)]
struct Settings {
    fs_khz: usize,
    packet_ms: u32,
    bitrate: i32,
    complexity: u8,
    packet_loss: u8,
    has_fec: bool,
    rate_control: RateControl,
    max_bits: i32,
}

/// A number of packets with the same settings and kind of audio.
#[derive(Clone, Debug)]
struct Segment {
    settings: Settings,
    sound: Sound,
    activity: OpusActivity,
    packets: usize,
}

/// A step of the frame analysis.
#[derive(Clone, Copy, Debug)]
enum Step {
    FindPitchLags,
    AnalyzeNoiseShape,
    FindPredCoefs,
    ProcessGains,
}

const STEPS: [Step; 4] = [
    Step::FindPitchLags,
    Step::AnalyzeNoiseShape,
    Step::FindPredCoefs,
    Step::ProcessGains,
];

/// The state of an encoder channel in C.
#[derive(Clone)]
struct CState(Vec<u64>);

impl CState {
    fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr().cast()
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }

    /// Returns a state that `silk_init_encoder` set up.
    fn new(arch: i32) -> Self {
        // SAFETY: the function takes no arguments.
        let size = unsafe { opurs_silk_state_size() };
        let mut st = Self(vec![0; size.div_ceil(8)]);
        // SAFETY: the allocation has at least the size of C's state, and is aligned for the
        // pointers in it.
        assert_eq!(unsafe { silk_init_encoder(st.as_mut_ptr(), arch) }, 0);
        st
    }
}

/// The frame parameters and the residual of the pitch analysis on one side.
#[derive(Clone)]
struct Analysis<P> {
    params: P,
    residual: [f32; RESIDUAL_LEN],
}

fn new_params() -> EncoderFrameParams {
    EncoderFrameParams {
        gains: [0.0; 4],
        pred_coef: [[0.0; 16]; 2],
        ltp_coef: [0.0; 20],
        ltp_scale: 0.0,
        pitch_l: [0; 4],
        ar: [0.0; 96],
        lf_ma_shp: [0.0; 4],
        lf_ar_shp: [0.0; 4],
        tilt: [0.0; 4],
        harm_shape_gain: [0.0; 4],
        lambda: 0.0,
        input_quality: 0.0,
        coding_quality: 0.0,
        pred_gain: 0.0,
        lt_pred_cod_gain: 0.0,
        res_nrg: [0.0; 4],
        gains_unq_q16: [0; 4],
        last_gain_index_prev: 0,
    }
}

/// Returns the values of [`SETTINGS`].
fn read_settings(st: &EncoderState) -> [i32; SETTINGS.len()] {
    let s = &st.common;
    let lengths = [
        s.fs_khz,
        s.nb_subfr,
        s.frame_length,
        s.subfr_length,
        s.ltp_mem_length,
        s.la_pitch,
        s.la_shape,
        s.shape_win_length,
        s.pitch_lpc_win_length,
        s.packet_size_ms as usize,
        s.n_frames_per_packet,
        usize::from(s.complexity),
        s.n_states_delayed_decision,
        usize::from(s.use_interpolated_nlsfs),
        s.shaping_lpc_order,
        s.predict_lpc_order,
        s.pitch_estimation_complexity as usize,
        s.pitch_estimation_lpc_order,
    ];
    let rest = [
        s.pitch_estimation_threshold_q16,
        s.nlsf_msvq_survivors as i32,
        s.warping_q16,
        i32::from(s.use_cbr),
        i32::from(s.packet_loss_perc),
        i32::from(s.lbrr_enabled),
        s.lbrr_gain_increases,
        s.snr_db_q7,
        s.target_rate_bps,
        i32::from(s.first_frame_after_reset),
        s.prev_lag as i32,
        s.prev_signal_type as i32,
        s.sum_log_gain_q7,
        s.speech_activity_q8,
        s.input_tilt_q15,
        s.input_quality_bands_q15[0],
        s.input_quality_bands_q15[1],
        s.input_quality_bands_q15[2],
        s.input_quality_bands_q15[3],
    ];
    let mut settings = [0; SETTINGS.len()];
    let (first, second) = settings.split_at_mut(lengths.len());
    first.copy_from_slice(&lengths.map(|x| x as i32));
    second.copy_from_slice(&rest);
    settings
}

/// Returns the values that the analysis functions leave in the state.
fn read_results(st: &EncoderState) -> Fields {
    let (indices, shape) = (&st.common.indices, &st.shape);
    let mut fields = Fields::default();
    fields.push_ints("signal_type", &[indices.signal_type as i32]);
    fields.push_ints("lag_index", &[i32::from(indices.lag_index)]);
    fields.push_ints("contour_index", &[i32::from(indices.contour_index)]);
    fields.push_floats("ltp_corr", &[st.ltp_corr]);
    fields.push_floats("harm_shape_gain_smth", &[shape.harm_shape_gain_smth]);
    fields.push_floats("tilt_smth", &[shape.tilt_smth]);
    fields.push_ints("quant_offset_type", &[indices.quant_offset_type as i32]);
    fields.push_ints("ltp_index", &indices.ltp_index.map(i32::from));
    fields.push_ints("per_index", &[i32::from(indices.per_index)]);
    fields.push_ints("ltp_scale_index", &[i32::from(indices.ltp_scale_index)]);
    fields.push_ints("sum_log_gain_q7", &[st.common.sum_log_gain_q7]);
    fields.push_ints("nlsf_indices", &indices.nlsf_indices.map(i32::from));
    let interpolation = i32::from(indices.nlsf_interp_coef_q2);
    fields.push_ints("nlsf_interp_coef_q2", &[interpolation]);
    fields.push_ints("prev_nlsfq_q15", &st.common.prev_nlsfq_q15.map(i32::from));
    fields.push_ints("gains_indices", &indices.gains_indices.map(i32::from));
    fields.push_ints("last_gain_index", &[i32::from(shape.last_gain_index)]);
    fields
}

/// Returns the values of C in the order of [`read_results`].
fn read_c_results(st: &CState) -> Fields {
    let (mut indices, mut shape) = (CIndices::default(), CShape::default());
    let (mut ltp_corr, mut sum_log_gain_q7, mut prev_nlsfq_q15) = (0.0, 0, [0; 16]);
    // SAFETY: `st` is an initialized state, and the other pointers lead to variables with the types
    // of C, which only writes them.
    unsafe {
        opurs_silk_read_results(
            st.as_ptr(),
            &raw mut indices,
            &raw mut shape,
            &raw mut ltp_corr,
            &raw mut sum_log_gain_q7,
            prev_nlsfq_q15.as_mut_ptr(),
        );
    }
    let mut fields = Fields::default();
    fields.push_ints("signal_type", &[i32::from(indices.signal_type)]);
    fields.push_ints("lag_index", &[i32::from(indices.lag_index)]);
    fields.push_ints("contour_index", &[i32::from(indices.contour_index)]);
    fields.push_floats("ltp_corr", &[ltp_corr]);
    fields.push_floats("harm_shape_gain_smth", &[shape.harm_shape_gain_smth]);
    fields.push_floats("tilt_smth", &[shape.tilt_smth]);
    fields.push_ints("quant_offset_type", &[i32::from(indices.quant_offset_type)]);
    fields.push_ints("ltp_index", &indices.ltp_index.map(i32::from));
    fields.push_ints("per_index", &[i32::from(indices.per_index)]);
    fields.push_ints("ltp_scale_index", &[i32::from(indices.ltp_scale_index)]);
    fields.push_ints("sum_log_gain_q7", &[sum_log_gain_q7]);
    fields.push_ints("nlsf_indices", &indices.nlsf_indices.map(i32::from));
    let interpolation = i32::from(indices.nlsf_interp_coef_q2);
    fields.push_ints("nlsf_interp_coef_q2", &[interpolation]);
    fields.push_ints("prev_nlsfq_q15", &prev_nlsfq_q15.map(i32::from));
    fields.push_ints("gains_indices", &indices.gains_indices.map(i32::from));
    fields.push_ints("last_gain_index", &[i32::from(shape.last_gain_index)]);
    fields
}

/// Returns the frame parameters in the order the steps compute them.
fn read_params(analysis: &Analysis<EncoderFrameParams>) -> Fields {
    let params = &analysis.params;
    let mut fields = Fields::default();
    fields.push_floats("residual", &analysis.residual);
    fields.push_floats("pred_gain", &[params.pred_gain]);
    fields.push_ints("pitch_l", &params.pitch_l.map(|lag| lag as i32));
    fields.push_floats("input_quality", &[params.input_quality]);
    fields.push_floats("coding_quality", &[params.coding_quality]);
    fields.push_floats("ar", &params.ar);
    fields.push_floats("lf_ma_shp", &params.lf_ma_shp);
    fields.push_floats("lf_ar_shp", &params.lf_ar_shp);
    fields.push_floats("tilt", &params.tilt);
    fields.push_floats("harm_shape_gain", &params.harm_shape_gain);
    fields.push_floats("ltp_coef", &params.ltp_coef);
    fields.push_floats("ltp_scale", &[params.ltp_scale]);
    fields.push_floats("lt_pred_cod_gain", &[params.lt_pred_cod_gain]);
    fields.push_floats("pred_coef", params.pred_coef.as_flattened());
    fields.push_floats("res_nrg", &params.res_nrg);
    fields.push_ints("gains_unq_q16", &params.gains_unq_q16);
    fields.push_ints(
        "last_gain_index_prev",
        &[i32::from(params.last_gain_index_prev)],
    );
    fields.push_floats("gains", &params.gains);
    fields.push_floats("lambda", &[params.lambda]);
    fields
}

/// Returns the frame parameters of C in the order of [`read_params`].
fn read_c_params(analysis: &Analysis<CFrameParams>) -> Fields {
    let params = &analysis.params;
    let mut fields = Fields::default();
    fields.push_floats("residual", &analysis.residual);
    fields.push_floats("pred_gain", &[params.pred_gain]);
    fields.push_ints("pitch_l", &params.pitch_l);
    fields.push_floats("input_quality", &[params.input_quality]);
    fields.push_floats("coding_quality", &[params.coding_quality]);
    fields.push_floats("ar", &params.ar);
    fields.push_floats("lf_ma_shp", &params.lf_ma_shp);
    fields.push_floats("lf_ar_shp", &params.lf_ar_shp);
    fields.push_floats("tilt", &params.tilt);
    fields.push_floats("harm_shape_gain", &params.harm_shape_gain);
    fields.push_floats("ltp_coef", &params.ltp_coef);
    fields.push_floats("ltp_scale", &[params.ltp_scale]);
    fields.push_floats("lt_pred_cod_gain", &[params.lt_pred_cod_gain]);
    fields.push_floats("pred_coef", params.pred_coef.as_flattened());
    fields.push_floats("res_nrg", &params.res_nrg);
    fields.push_ints("gains_unq_q16", &params.gains_unq_q16);
    fields.push_ints(
        "last_gain_index_prev",
        &[i32::from(params.last_gain_index_prev)],
    );
    fields.push_floats("gains", &params.gains);
    fields.push_floats("lambda", &[params.lambda]);
    fields
}

/// Moves the input to `x_buf`, as the start of [`EncoderState::encode_frame`] does.
///
/// It does not set the seed of the frame, because no step reads it.
fn fill_x_buf(st: &mut EncoderState) {
    let s = &mut st.common;
    let len = s.frame_length;
    s.low_pass.filter(&mut s.input_buf[1..=len]);
    let start = s.ltp_mem_length + LA_SHAPE_MS * s.fs_khz;
    let x_new = &mut st.x_buf[start..start + len];
    short2float_array(x_new, &s.input_buf[1..=len]);
    for i in 0..8 {
        x_new[i * (len >> 3)] += (1 - (i & 2) as i32) as f32 * 1e-6;
    }
}

fn run_step(
    st: &mut EncoderState,
    analysis: &mut Analysis<EncoderFrameParams>,
    step: Step,
    cond_coding: CodingMode,
) {
    let Analysis { params, residual } = analysis;
    let (ltp_mem, frame_len) = (st.common.ltp_mem_length, st.common.frame_length);
    let x = st.x_buf;
    match step {
        Step::FindPitchLags => {
            let len = ltp_mem + frame_len + st.common.la_pitch;
            let arch = st.common.arch;
            st.find_pitch_lags(params, &mut residual[..len], &x[..len], arch);
        }
        Step::AnalyzeNoiseShape => {
            let s = &st.common;
            let start = ltp_mem - s.la_shape;
            let len = (s.nb_subfr - 1) * s.subfr_length + s.shape_win_length;
            st.analyze_noise_shape(
                params,
                &residual[ltp_mem..][..frame_len],
                &x[start..][..len],
            );
        }
        Step::FindPredCoefs => {
            let len = ltp_mem + frame_len;
            st.find_pred_coefs(params, &residual[..len + LTP_ORDER], &x[..len], cond_coding);
        }
        Step::ProcessGains => st.process_gains(params, cond_coding),
    }
}

fn run_c_step(
    st: &mut CState,
    analysis: &mut Analysis<CFrameParams>,
    step: Step,
    x_frame: *const f32,
    ltp_mem: usize,
    cond_coding: CodingMode,
) {
    let params = &raw mut analysis.params;
    let residual = analysis.residual.as_mut_ptr();
    let st = st.as_mut_ptr();
    let cond_coding = cond_coding as i32;
    // SAFETY: `st` is an initialized and configured state, and `x_frame` points to the frame in its
    // `x_buf`, with the history and the lookahead around it that C reads. `params` has the layout
    // and size of C's struct. `residual` has room for the longest residual, which starts `ltp_mem`
    // samples before the frame. The arch level is one that this CPU supports.
    unsafe {
        let res_frame = residual.add(ltp_mem);
        match step {
            Step::FindPitchLags => {
                silk_find_pitch_lags_FLP(st, params, residual, x_frame, select_arch().level());
            }
            Step::AnalyzeNoiseShape => {
                silk_noise_shape_analysis_FLP(st, params, res_frame, x_frame);
            }
            Step::FindPredCoefs => {
                silk_find_pred_coefs_FLP(st, params, res_frame, x_frame, cond_coding);
            }
            Step::ProcessGains => silk_process_gains_FLP(st, params, cond_coding),
        }
    }
}

/// An encoder channel of opurs and of C, with states of their own.
struct ChannelPair {
    rust: EncoderState,
    c: CState,
}

impl ChannelPair {
    fn new() -> Self {
        // SAFETY: the functions take no arguments.
        let sizes = unsafe {
            [
                opurs_silk_control_size(),
                opurs_silk_indices_size(),
                opurs_silk_shape_size(),
            ]
        };
        assert_eq!(
            sizes,
            [
                size_of::<CFrameParams>(),
                size_of::<CIndices>(),
                size_of::<CShape>(),
            ]
        );
        let arch = select_arch();
        let mut rust = EncoderState::default();
        rust.reset(arch);
        Self {
            rust,
            c: CState::new(arch.level()),
        }
    }

    fn compare_settings(&self) -> Option<String> {
        let mut c_settings = [0; SETTINGS.len()];
        // SAFETY: the state is initialized, and `c_settings` has room for all settings C copies.
        unsafe { opurs_silk_read_settings(self.c.as_ptr(), c_settings.as_mut_ptr()) };
        let (mut fields, mut c_fields) = (Fields::default(), Fields::default());
        for ((field, rust), c) in SETTINGS
            .into_iter()
            .zip(read_settings(&self.rust))
            .zip(c_settings)
        {
            fields.push_ints(field, &[rust]);
            c_fields.push_ints(field, &[c]);
        }
        fields
            .find_difference(&c_fields)
            .or_else(|| read_results(&self.rust).find_difference(&read_c_results(&self.c)))
    }

    /// Configures both for the next packet.
    fn configure(&mut self, settings: &Settings) -> Option<String> {
        let rate = settings.fs_khz as u32 * 1000;
        let use_cbr = settings.rate_control == RateControl::Cbr;
        let mut control = EncoderControl {
            n_channels_api: 1,
            n_channels_internal: 1,
            api_sample_rate: 16_000,
            max_internal_sample_rate: rate,
            min_internal_sample_rate: rate,
            desired_internal_sample_rate: rate,
            payload_size_ms: settings.packet_ms,
            bit_rate: settings.bitrate,
            packet_loss_percentage: settings.packet_loss,
            complexity: settings.complexity,
            use_in_band_fec: settings.has_fec,
            lbrr_coded: settings.has_fec,
            use_cbr,
            ..EncoderControl::default()
        };
        self.rust.common.n_frames_encoded = 0;
        let result = self.rust.apply_control(&mut control, 0, 0);
        self.rust.common.control_snr(settings.bitrate);
        // SAFETY: the state is initialized, and C accepts these settings.
        let c_result = unsafe {
            opurs_silk_configure(
                self.c.as_mut_ptr(),
                settings.fs_khz as i32,
                settings.packet_ms as i32,
                settings.bitrate,
                i32::from(settings.complexity),
                i32::from(settings.packet_loss),
                i32::from(settings.has_fec),
                i32::from(use_cbr),
            )
        };
        assert_eq!((result, c_result), (Ok(()), 0));
        self.compare_settings()
    }

    /// Runs the steps on copies of the states, and returns the first difference.
    fn compare_steps(&self, cond_coding: CodingMode) -> Option<String> {
        let (mut rust, mut c) = (self.rust, self.c.clone());
        let mut analysis = Analysis {
            params: new_params(),
            residual: [0.0; RESIDUAL_LEN],
        };
        let mut c_analysis = Analysis {
            // SAFETY: the struct holds only integers and floats, for which zeros are valid.
            params: unsafe { mem::zeroed() },
            residual: [0.0; RESIDUAL_LEN],
        };
        fill_x_buf(&mut rust);
        // SAFETY: the state is initialized and configured, and holds the input of a frame.
        let x_frame = unsafe { opurs_silk_fill_x_buf(c.as_mut_ptr()) };
        for step in STEPS {
            run_step(&mut rust, &mut analysis, step, cond_coding);
            let ltp_mem = rust.common.ltp_mem_length;
            run_c_step(&mut c, &mut c_analysis, step, x_frame, ltp_mem, cond_coding);
            let difference = read_params(&analysis)
                .find_difference(&read_c_params(&c_analysis))
                .or_else(|| read_results(&rust).find_difference(&read_c_results(&c)));
            if let Some(difference) = difference {
                return Some(format!("{step:?}: {difference}"));
            }
        }
        None
    }

    /// Encodes `pcm` with both, and returns the first difference.
    fn encode(
        &mut self,
        pcm: &[i16],
        activity: OpusActivity,
        settings: &Settings,
    ) -> Option<String> {
        let cond_coding = if self.rust.common.n_frames_encoded == 0 {
            CodingMode::Independently
        } else {
            CodingMode::Conditionally
        };
        self.rust.common.input_buf[1..=pcm.len()].copy_from_slice(pcm);
        self.rust.detect_voice_activity(activity);
        // SAFETY: the state is initialized and configured, and `pcm` holds the samples of a frame,
        // whose length is the same on both sides, as `configure` checked.
        unsafe { opurs_silk_detect_activity(self.c.as_mut_ptr(), pcm.as_ptr(), activity as i32) };
        if let Some(difference) = self.compare_settings() {
            return Some(format!("voice activity: {difference}"));
        }
        if let Some(difference) = self.compare_steps(cond_coding) {
            return Some(difference);
        }

        let (mut packet, mut c_packet) = ([0; MAX_PACKET], [0; MAX_PACKET]);
        let mut range_coder = RangeCoder::new_encoder(&mut packet);
        let len = self.rust.encode_frame(
            Some(&mut range_coder),
            cond_coding,
            settings.max_bits,
            settings.rate_control,
        );
        self.rust.common.controlled_since_last_payload = false;
        self.rust.common.n_frames_encoded += 1;
        let mut c_range = 0;
        // SAFETY: the state is initialized, configured and holds the input of a frame. `c_packet`
        // has room for `MAX_PACKET` bytes, and `c_range` takes the state of the range coder.
        let c_len = unsafe {
            opurs_silk_encode_frame(
                self.c.as_mut_ptr(),
                c_packet.as_mut_ptr(),
                MAX_PACKET as i32,
                cond_coding as i32,
                settings.max_bits,
                i32::from(settings.rate_control == RateControl::Cbr),
                &raw mut c_range,
            )
        };
        let (mut fields, mut c_fields) = (Fields::default(), Fields::default());
        fields.push_ints("bytes", &[len]);
        fields.push_ints("range", &[range_coder.rng().cast_signed()]);
        c_fields.push_ints("bytes", &[c_len]);
        c_fields.push_ints("range", &[c_range.cast_signed()]);
        let difference = fields
            .find_difference(&c_fields)
            .or_else(|| self.compare_settings())?;
        Some(format!("encoded frame: {difference}"))
    }
}

fn settings() -> impl Strategy<Value = Settings> {
    (
        prop::sample::select(&[8, 12, 16]),
        prop::sample::select(&[10, 20, 20, 20, 40, 60]),
        5_000..80_000i32,
        0..=10u8,
        prop_oneof![1 => Just(0), 1 => 0..=100u8],
        any::<bool>(),
        prop::sample::select(&[
            RateControl::Vbr,
            RateControl::ConstrainedVbr,
            RateControl::Cbr,
        ]),
        prop_oneof![2 => Just(8 * MAX_PACKET as i32), 1 => 100..4_000i32],
    )
        .prop_map(
            |(
                fs_khz,
                packet_ms,
                bitrate,
                complexity,
                packet_loss,
                has_fec,
                rate_control,
                max_bits,
            )| {
                Settings {
                    fs_khz,
                    packet_ms,
                    bitrate,
                    complexity,
                    packet_loss,
                    has_fec,
                    rate_control,
                    max_bits,
                }
            },
        )
}

fn segment() -> impl Strategy<Value = Segment> {
    let activity = prop::sample::select(&[
        OpusActivity::Undecided,
        OpusActivity::Inactive,
        OpusActivity::Active,
        OpusActivity::Active,
    ]);
    (settings(), sound(), activity, 1..16usize).prop_map(|(settings, sound, activity, packets)| {
        Segment {
            settings,
            sound,
            activity,
            packets,
        }
    })
}

fn run(segments: &[Segment]) -> Result<(), TestCaseError> {
    let mut pair = ChannelPair::new();
    let fail = |frame: usize, difference: Option<String>| match difference {
        Some(difference) => Err(TestCaseError::fail(format!("frame {frame}: {difference}"))),
        None => Ok(()),
    };
    fail(0, pair.compare_settings())?;
    let mut frame = 0;
    for Segment {
        settings,
        sound,
        activity,
        packets,
    } in segments
    {
        let mut renderer = SoundRenderer::new(settings.fs_khz * 1000);
        for _ in 0..*packets {
            fail(frame, pair.configure(settings))?;
            for _ in 0..pair.rust.common.n_frames_per_packet {
                let len = pair.rust.common.frame_length;
                let pcm: Vec<_> = (0..len).map(|_| renderer.render(*sound) as i16).collect();
                fail(frame, pair.encode(&pcm, *activity, settings))?;
                frame += 1;
            }
        }
    }
    Ok(())
}

/// Returns C's autocorrelation of a window for a warped frequency axis.
fn autocorrelate_in_c(
    window: &[f32; SHAPE_LPC_WIN_MAX],
    warping: f32,
    length: usize,
    order: usize,
) -> [f32; 25] {
    assert!(length <= window.len() && order < 25);
    let mut corr = [1.0; 25];
    // SAFETY: `window` holds at least `length` samples, and `corr` has room for `order + 1` values.
    unsafe {
        silk_warped_autocorrelation_FLP(
            corr.as_mut_ptr(),
            window.as_ptr(),
            warping,
            length as i32,
            order as i32,
        );
    }
    corr
}

/// Returns a window whose products cancel in the sum of the odd `lag`, up to rounding errors.
///
/// The order of the additions then changes the sum, despite the rounding to `f32`.
fn setup_cancelling_window(
    rng: &mut TestRng,
    warping: f32,
    length: usize,
    lag: usize,
) -> [f32; SHAPE_LPC_WIN_MAX] {
    let half = (length - 24) / 2;
    let mut window = [0.0; SHAPE_LPC_WIN_MAX];
    for n in 0..half {
        let sample = 32768.0 * rng.next_f32().abs();
        window[n] = sample;
        window[length - half + n] = if n % 2 == 0 { sample } else { -sample };
    }
    window[half] = 1.0;
    // Finds the factor between two others, one for a sum below 0 and one for a sum above 0.
    let mut scale = |samples: Range<usize>, mut below: f32, mut above: f32| {
        let unscaled = window;
        for _ in 0..40 {
            let factor = f32::midpoint(below, above);
            for n in samples.clone() {
                window[n] = unscaled[n] * factor;
            }
            if autocorrelate_in_c(&window, warping, length, lag + 1)[lag] < 0.0 {
                below = factor;
            } else {
                above = factor;
            }
        }
    };
    scale(length - half..length, 16.0, 0.0);
    scale(half..half + 1, -16.0, 16.0);
    window
}

fn assert_warped_autocorrelations_match_c<const WINDOWS: usize>(
    windows: &[[f32; SHAPE_LPC_WIN_MAX]; WINDOWS],
    warping: f32,
    length: usize,
    order: usize,
) {
    let expected = windows.map(|window| autocorrelate_in_c(&window, warping, length, order));
    for level in parity::arch_levels() {
        let mut corr = [[1.0; 25]; WINDOWS];
        let arch = detect_arch().capped(level);
        warped_autocorrelation(&mut corr, windows, warping, length, order, arch);
        assert_eq!(
            corr.map(|corr| corr.map(f32::to_bits)),
            expected.map(|corr| corr.map(f32::to_bits)),
            "{arch:?}, {WINDOWS} windows, warping {warping}, length {length}, order {order}"
        );
    }
}

#[test]
fn warped_autocorrelations_match_c() {
    let mut rng = TestRng::from_iseed(0x3a9);
    // The energy is halfway between two `f32` values, and the small samples count only if two of
    // them are added to each other first.
    let mut halfway = [0.0; SHAPE_LPC_WIN_MAX];
    halfway[..4].copy_from_slice(&[1.0, 2.0f32.powi(-12), 9.4e-9, 9.4e-9]);
    halfway[60..62].fill(9.4e-9);
    // The encoder has lengths of 88 to 240.
    for length in (86..=91).chain(177..=180).chain(237..=240) {
        for warping in [0.12, 0.19, 0.25] {
            let [first, second] =
                [3, 5].map(|lag| setup_cancelling_window(&mut rng, warping, length, lag));
            let noise = [(); SHAPE_LPC_WIN_MAX].map(|()| 32768.0 * rng.next_f32());
            let windows = [first, halfway, noise, second];
            for order in [12, 14, 16, 20, 24] {
                assert_warped_autocorrelations_match_c(&windows, warping, length, order);
                assert_warped_autocorrelations_match_c(&[first, second], warping, length, order);
            }
        }
    }
}

proptest! {
    #[test]
    fn silk_frame_analysis_matches_c(
        level in prop::sample::select(parity::arch_levels()),
        segments in prop::collection::vec(segment(), 1..12),
    ) {
        parity::set_arch_cap(level);
        prop_assert_eq!(select_arch(), detect_arch().capped(level));
        run(&segments)?;
    }
}
