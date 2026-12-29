//! Constants of the SILK codec.
// Upstream C: `silk/define.h`

pub(crate) const MAX_LPC_ORDER: usize = 16;
pub(crate) const MIN_LPC_ORDER: usize = 10;
pub(crate) const MAX_NB_SUBFR: usize = 4;
pub(crate) const SHELL_CODEC_FRAME_LENGTH: usize = 16;
pub(crate) const N_RATE_LEVELS: usize = 10;
/// Maximum sum of pulses per shell coding frame.
pub(crate) const MAX_PULSES: usize = 16;
pub(crate) const MAX_SHAPE_LPC_ORDER: usize = 24;
pub(crate) const HARM_SHAPE_FIR_TAPS: usize = 3;
pub(crate) const LTP_ORDER: usize = 5;
pub(crate) const NSQ_LPC_BUF_LENGTH: usize = MAX_LPC_ORDER;
pub(crate) const STEREO_INTERP_LEN_MS: usize = 8;
/// Milliseconds of lookahead for noise shape analysis.
pub(crate) const LA_SHAPE_MS: usize = 5;
pub(crate) const STEREO_QUANT_SUB_STEPS: i32 = 5;
pub(crate) const STEREO_QUANT_TAB_SIZE: usize = 16;
pub(crate) const MAX_DEL_DEC_STATES: usize = 4;
pub(crate) const SUB_FRAME_LENGTH_MS: usize = 5;
pub(crate) const NLSF_QUANT_MAX_AMPLITUDE: i32 = 4;
pub(crate) const MAX_FS_KHZ: usize = 16;
pub(crate) const SHAPE_LPC_WIN_MAX: usize = 15 * MAX_FS_KHZ;

#[cfg(feature = "qext")]
pub(crate) const MAX_API_FS_KHZ: usize = 96;

#[cfg(not(feature = "qext"))]
pub(crate) const MAX_API_FS_KHZ: usize = 48;
pub(crate) const ENCODER_NUM_CHANNELS: usize = 2;
pub(crate) const QUANT_LEVEL_ADJUST_Q10: i32 = 80;
pub(crate) const MIN_QGAIN_DB: i32 = 2;
pub(crate) const MAX_QGAIN_DB: i32 = 88;
pub(crate) const MIN_DELTA_GAIN_QUANT: i8 = -4;
pub(crate) const N_LEVELS_QGAIN: i8 = 64;
pub(crate) const MAX_DELTA_GAIN_QUANT: i8 = 36;
pub(crate) const TRANSITION_NA: usize = 2;
pub(crate) const TRANSITION_NB: usize = 3;
pub(crate) const TRANSITION_INT_NUM: usize = 5;
pub(crate) const OFFSET_UVL_Q10: i32 = 100;
pub(crate) const OFFSET_UVH_Q10: i32 = 240;
pub(crate) const OFFSET_VL_Q10: i32 = 32;
pub(crate) const OFFSET_VH_Q10: i32 = 100;
const NLSF_QUANT_DEL_DEC_STATES_LOG2: usize = 2;
pub(crate) const NLSF_QUANT_DEL_DEC_STATES: usize = (1) << NLSF_QUANT_DEL_DEC_STATES_LOG2;
pub(crate) const NLSF_QUANT_MAX_AMPLITUDE_EXT: i32 = 10;
pub(crate) const DECISION_DELAY: usize = 40;
pub(crate) const MAX_SUB_FRAME_LENGTH: usize = SUB_FRAME_LENGTH_MS * MAX_FS_KHZ;
pub(crate) const MAX_FRAME_LENGTH_MS: usize = SUB_FRAME_LENGTH_MS * MAX_NB_SUBFR;
pub(crate) const MAX_FRAME_LENGTH: usize = MAX_FRAME_LENGTH_MS * MAX_FS_KHZ;
/// 64 frames of 20 ms for each of the 4 steps between the 5 cutoff frequencies.
const TRANSITION_TIME_MS: usize = 5120;
pub(crate) const TRANSITION_FRAMES: usize = TRANSITION_TIME_MS / MAX_FRAME_LENGTH_MS;
/// Intervals in the piecewise linear cosine approximation table for the LSFs.
///
/// This is one less than the number of its entries.
pub(crate) const LSF_COS_TAB_SZ_FIX: usize = 128;
pub(crate) const MAX_LPC_STABILIZE_ITERATIONS: i32 = 16;
pub(crate) const MAX_PREDICTION_POWER_GAIN: f32 = 1e4f32;
/// 200 ms with frames of 20 ms.
pub(crate) const NB_SPEECH_FRAMES_BEFORE_DTX: usize = 10;
/// 400 ms with frames of 20 ms.
pub(crate) const MAX_CONSECUTIVE_DTX: usize = 20;
pub(crate) const BWE_AFTER_LOSS_Q16: i32 = 63570;
pub(crate) const MAX_PREDICTION_POWER_GAIN_AFTER_RESET: f32 = 1e2f32;
pub(crate) const VAD_N_BANDS: usize = 4;
/// Gives an SNR of 0 dB a speech activity of about 0.02.
pub(crate) const VAD_NEGATIVE_OFFSET_Q5: i32 = 128;
pub(crate) const VAD_NOISE_LEVEL_SMOOTH_COEF_Q16: i32 = 1024;
const VAD_INTERNAL_SUBFRAMES_LOG2: usize = 2;
pub(crate) const VAD_INTERNAL_SUBFRAMES: usize = (1) << VAD_INTERNAL_SUBFRAMES_LOG2;
pub(crate) const USE_HARM_SHAPING: i32 = 1;
pub(crate) const DTX_ACTIVITY_THRESHOLD: f32 = 0.1f32;

// Defines for CN generation

/// 2^floor(log2(MAX_FRAME_LENGTH))-1
pub(crate) const CNG_BUF_MASK_MAX: i32 = 255;

/// 0.0707, a tenth of 0.25^(1/4).
pub(crate) const CNG_GAIN_SMTH_Q16: i32 = 4634;

/// -3 dB, the drop in gain the comfort noise follows at once.
pub(crate) const CNG_GAIN_SMTH_THRESHOLD_Q16: i32 = 46396;

/// 0.25
pub(crate) const CNG_NLSF_SMTH_Q16: i32 = 16348;
