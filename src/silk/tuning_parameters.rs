//! Encoder tuning parameters.
// Upstream C: `silk/tuning_parameters.h`

/// Decay time for bitreservoir.
pub(crate) const BITRESERVOIR_DECAY_TIME_MS: i32 = 500;

//*******************
// Pitch estimator
//*******************

/// Level of noise floor for whitening filter LPC analysis in pitch analysis.
pub(crate) const FIND_PITCH_WHITE_NOISE_FRACTION: f32 = 1e-3;

/// Bandwidth expansion for whitening filter in pitch analysis.
pub(crate) const FIND_PITCH_BANDWIDTH_EXPANSION: f32 = 0.99;

//*******************
// Linear Prediction
//*******************

/// LPC analysis regularization.
pub(crate) const FIND_LPC_COND_FAC: f32 = 1e-5;

/// Max cumulative LTP gain.
pub(crate) const MAX_SUM_LOG_GAIN_DB: f32 = 250.0;

/// Lower limit for the energy dividing the LTP correlations, relative to the lagged energy.
pub(crate) const LTP_CORR_INV_MAX: f32 = 0.03;

//*******************
// High-pass filtering
//*******************

// Smoothing parameters for the low end of pitch frequency range estimation
pub(crate) const VARIABLE_HP_SMTH_COEF1: f32 = 0.1;
pub(crate) const VARIABLE_HP_SMTH_COEF2: f32 = 0.015;
pub(crate) const VARIABLE_HP_MAX_DELTA_FREQ: f32 = 0.4;

// Min and max cut-off frequency values (-3 dB points)
pub(crate) const VARIABLE_HP_MIN_CUTOFF_HZ: i32 = 60;
pub(crate) const VARIABLE_HP_MAX_CUTOFF_HZ: i32 = 100;

//*******************
// Various
//*******************

/// VAD threshold.
pub(crate) const SPEECH_ACTIVITY_DTX_THRES: f32 = 0.05;
/// Speech activity LBRR enable threshold.
pub(crate) const LBRR_SPEECH_ACTIVITY_THRES: f32 = 0.3;

//*******************
// Perceptual parameters
//*******************

/// Reduction in coding SNR during low speech activity.
pub(crate) const BG_SNR_DECR_DB: f32 = 2.0f32;
/// Factor for reducing quantization noise during voiced speech.
pub(crate) const HARM_SNR_INCR_DB: f32 = 2.0f32;
/// Sparseness threshold above which to use lower quantization offset during unvoiced.
pub(crate) const ENERGY_VARIATION_THRESHOLD_QNT_OFFSET: f32 = 0.6f32;
/// Warping control: the warping coefficient per kHz of the internal sample rate.
pub(crate) const WARPING_MULTIPLIER: f32 = 0.015;
/// Fraction added to first autocorrelation value.
pub(crate) const SHAPE_WHITE_NOISE_FRACTION: f32 = 3e-5f32;
/// Noise shaping filter chirp factor.
pub(crate) const BANDWIDTH_EXPANSION: f32 = 0.94f32;
/// Harmonic noise shaping.
pub(crate) const HARMONIC_SHAPING: f32 = 0.3f32;
/// Extra harmonic noise shaping for high bitrates or noisy input.
pub(crate) const HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING: f32 = 0.2f32;
/// Parameter for shaping noise towards higher frequencies.
pub(crate) const HP_NOISE_COEF: f32 = 0.25f32;
/// Parameter for shaping noise even more towards higher frequencies during voiced speech.
pub(crate) const HARM_HP_NOISE_COEF: f32 = 0.35f32;
/// Parameter for reducing noise at the very low frequencies.
pub(crate) const LOW_FREQ_SHAPING: f32 = 4.0f32;
/// Less reduction of noise at the very low frequencies for signals with low SNR there.
pub(crate) const LOW_QUALITY_LOW_FREQ_SHAPING_DECR: f32 = 0.5f32;
/// Subframe smoothing coefficient for harmonic shaping gain and tilt (lower -> more smoothing).
pub(crate) const SUBFR_SMTH_COEF: f32 = 0.4f32;

// parameters defining the R/d tradeoff in the residual quantizer
pub(crate) const LAMBDA_OFFSET: f32 = 1.2f32;
pub(crate) const LAMBDA_SPEECH_ACT: f32 = -0.2f32;
pub(crate) const LAMBDA_DELAYED_DECISIONS: f32 = -0.05f32;
pub(crate) const LAMBDA_INPUT_QUALITY: f32 = -0.1f32;
pub(crate) const LAMBDA_CODING_QUALITY: f32 = -0.2f32;
pub(crate) const LAMBDA_QUANT_OFFSET: f32 = 0.8f32;

/// Maximum time before allowing a bandwidth transition.
pub(crate) const MAX_BANDWIDTH_SWITCH_DELAY_MS: f32 = 5000.0;
