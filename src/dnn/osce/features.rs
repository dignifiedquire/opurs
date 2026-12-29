//! Features of the OSCE models.
// Upstream C: `dnn/osce_features.c`, `dnn/osce_config.h`, `dnn/osce_structs.h`

use core::{array, hint};

use num_complex::Complex32;

use crate::{
    dnn::spectrum::{NB_BANDS, dct, forward_transform},
    float,
    silk::indices::SignalType,
};

// ========== OSCE Config (osce_config.h) ==========

pub(crate) const OSCE_FEATURES_MAX_HISTORY: usize = 350;
pub(crate) const OSCE_FEATURE_DIM: usize = 93;
pub(crate) const OSCE_MAX_FEATURE_FRAMES: usize = 4;

pub(crate) const OSCE_CLEAN_SPEC_NUM_BANDS: usize = 64;
pub(crate) const OSCE_NOISY_SPEC_NUM_BANDS: usize = 18;

pub(crate) const OSCE_NO_PITCH_VALUE: usize = 7;

pub(crate) const OSCE_CLEAN_SPEC_START: usize = 0;
pub(crate) const OSCE_CLEAN_SPEC_LENGTH: usize = 64;
pub(crate) const OSCE_NOISY_CEPSTRUM_START: usize = 64;
pub(crate) const OSCE_NOISY_CEPSTRUM_LENGTH: usize = 18;
pub(crate) const OSCE_ACORR_START: usize = 82;
pub(crate) const OSCE_LTP_START: usize = 87;
pub(crate) const OSCE_LTP_LENGTH: usize = 5;
pub(crate) const OSCE_LOG_GAIN_START: usize = 92;

// ========== BWE Config (osce_config.h) ==========

pub const OSCE_BWE_MAX_INSTAFREQ_BIN: usize = 40;
pub(crate) const OSCE_BWE_HALF_WINDOW_SIZE: usize = 160;
pub(crate) const OSCE_BWE_WINDOW_SIZE: usize = 2 * OSCE_BWE_HALF_WINDOW_SIZE;
pub(crate) const OSCE_BWE_NUM_BANDS: usize = 32;
pub const OSCE_BWE_FEATURE_DIM: usize = 114;

const OSCE_SPEC_WINDOW_SIZE: usize = 320;
const OSCE_SPEC_NUM_FREQS: usize = 161;

// ========== Feature Tables (osce_features.c) ==========

const CENTER_BINS_CLEAN: [usize; 64] = [
    0, 2, 5, 8, 10, 12, 15, 18, 20, 22, 25, 28, 30, 33, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60,
    62, 65, 68, 70, 73, 75, 78, 80, 82, 85, 88, 90, 92, 95, 98, 100, 102, 105, 108, 110, 112, 115,
    118, 120, 122, 125, 128, 130, 132, 135, 138, 140, 142, 145, 148, 150, 152, 155, 160,
];

const CENTER_BINS_NOISY: [usize; 18] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 136, 160,
];

const BAND_WEIGHTS_CLEAN: [f32; 64] = [
    0.666666666667,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.333333333333,
    0.400000000000,
    0.500000000000,
    0.400000000000,
    0.250000000000,
    0.333333333333,
];

const BAND_WEIGHTS_NOISY: [f32; 18] = [
    0.400000000000,
    0.250000000000,
    0.250000000000,
    0.250000000000,
    0.250000000000,
    0.250000000000,
    0.250000000000,
    0.250000000000,
    0.166666666667,
    0.125000000000,
    0.125000000000,
    0.125000000000,
    0.083333333333,
    0.062500000000,
    0.062500000000,
    0.050000000000,
    0.041666666667,
    0.080000000000,
];

/// Precomputed 320-sample sine window.
///
/// Values are `sin(PI * (i + 0.5) / 320)` for i in 0..160, mirrored for 160..320.
/// Stored as hex literals for bit-exact reproducibility across platforms (different
/// libm implementations of `sin()` can differ by 1 ULP).
// Upstream C: dnn/osce_features.c:osce_window
#[rustfmt::skip]
const OSCE_WINDOW: [f32; 320] = [
    f32::from_bits(0x3ba0d951), f32::from_bits(0x3c7143fe), f32::from_bits(0x3cc90ab0), f32::from_bits(0x3d0cb735), f32::from_bits(0x3d34e59a),
    f32::from_bits(0x3d5d0f88), f32::from_bits(0x3d829a01), f32::from_bits(0x3d96a905), f32::from_bits(0x3daab451), f32::from_bits(0x3dbebb67),
    f32::from_bits(0x3dd2bdc8), f32::from_bits(0x3de6baf6), f32::from_bits(0x3dfab273), f32::from_bits(0x3e0751e0), f32::from_bits(0x3e114730),
    f32::from_bits(0x3e1b38ea), f32::from_bits(0x3e2526d0), f32::from_bits(0x3e2f10a2), f32::from_bits(0x3e38f623), f32::from_bits(0x3e42d713),
    f32::from_bits(0x3e4cb335), f32::from_bits(0x3e568a4a), f32::from_bits(0x3e605c13), f32::from_bits(0x3e6a2854), f32::from_bits(0x3e73eecd),
    f32::from_bits(0x3e7daf42), f32::from_bits(0x3e83b4ba), f32::from_bits(0x3e888e93), f32::from_bits(0x3e8d650e), f32::from_bits(0x3e92380b),
    f32::from_bits(0x3e97076d), f32::from_bits(0x3e9bd315), f32::from_bits(0x3ea09ae5), f32::from_bits(0x3ea55ebe), f32::from_bits(0x3eaa1e82),
    f32::from_bits(0x3eaeda15), f32::from_bits(0x3eb39156), f32::from_bits(0x3eb8442a), f32::from_bits(0x3ebcf271), f32::from_bits(0x3ec19c0f),
    f32::from_bits(0x3ec640e6), f32::from_bits(0x3ecae0d9), f32::from_bits(0x3ecf7bca), f32::from_bits(0x3ed4119d), f32::from_bits(0x3ed8a234),
    f32::from_bits(0x3edd2d73), f32::from_bits(0x3ee1b33d), f32::from_bits(0x3ee63375), f32::from_bits(0x3eeaadff), f32::from_bits(0x3eef22bf),
    f32::from_bits(0x3ef39198), f32::from_bits(0x3ef7fa6f), f32::from_bits(0x3efc5d27), f32::from_bits(0x3f005cd3), f32::from_bits(0x3f0287e7),
    f32::from_bits(0x3f04afc3), f32::from_bits(0x3f06d459), f32::from_bits(0x3f08f59b), f32::from_bits(0x3f0b137c), f32::from_bits(0x3f0d2dee),
    f32::from_bits(0x3f0f44e5), f32::from_bits(0x3f115853), f32::from_bits(0x3f13682a), f32::from_bits(0x3f15745f), f32::from_bits(0x3f177ce4),
    f32::from_bits(0x3f1981ab), f32::from_bits(0x3f1b82a9), f32::from_bits(0x3f1d7fd1), f32::from_bits(0x3f1f7916), f32::from_bits(0x3f216e6c),
    f32::from_bits(0x3f235fc6), f32::from_bits(0x3f254d18), f32::from_bits(0x3f273656), f32::from_bits(0x3f291b74), f32::from_bits(0x3f2afc65),
    f32::from_bits(0x3f2cd91f), f32::from_bits(0x3f2eb194), f32::from_bits(0x3f3085bb), f32::from_bits(0x3f325586), f32::from_bits(0x3f3420eb),
    f32::from_bits(0x3f35e7de), f32::from_bits(0x3f37aa54), f32::from_bits(0x3f396842), f32::from_bits(0x3f3b219d), f32::from_bits(0x3f3cd659),
    f32::from_bits(0x3f3e866d), f32::from_bits(0x3f4031ce), f32::from_bits(0x3f41d870), f32::from_bits(0x3f437a4a), f32::from_bits(0x3f451752),
    f32::from_bits(0x3f46af7c), f32::from_bits(0x3f4842c0), f32::from_bits(0x3f49d112), f32::from_bits(0x3f4b5a6a), f32::from_bits(0x3f4cdebd),
    f32::from_bits(0x3f4e5e02), f32::from_bits(0x3f4fd830), f32::from_bits(0x3f514d3d), f32::from_bits(0x3f52bd20), f32::from_bits(0x3f5427cf),
    f32::from_bits(0x3f558d43), f32::from_bits(0x3f56ed72), f32::from_bits(0x3f584853), f32::from_bits(0x3f599dde), f32::from_bits(0x3f5aee0a),
    f32::from_bits(0x3f5c38d0), f32::from_bits(0x3f5d7e26), f32::from_bits(0x3f5ebe05), f32::from_bits(0x3f5ff866), f32::from_bits(0x3f612d40),
    f32::from_bits(0x3f625c8b), f32::from_bits(0x3f638641), f32::from_bits(0x3f64aa59), f32::from_bits(0x3f65c8cd), f32::from_bits(0x3f66e196),
    f32::from_bits(0x3f67f4ac), f32::from_bits(0x3f690209), f32::from_bits(0x3f6a09a7), f32::from_bits(0x3f6b0b7e), f32::from_bits(0x3f6c0788),
    f32::from_bits(0x3f6cfdbf), f32::from_bits(0x3f6dee1e), f32::from_bits(0x3f6ed89e), f32::from_bits(0x3f6fbd39), f32::from_bits(0x3f709be9),
    f32::from_bits(0x3f7174aa), f32::from_bits(0x3f724776), f32::from_bits(0x3f731447), f32::from_bits(0x3f73db19), f32::from_bits(0x3f749be7),
    f32::from_bits(0x3f7556ac), f32::from_bits(0x3f760b62), f32::from_bits(0x3f76ba07), f32::from_bits(0x3f776296), f32::from_bits(0x3f780509),
    f32::from_bits(0x3f78a15e), f32::from_bits(0x3f793791), f32::from_bits(0x3f79c79d), f32::from_bits(0x3f7a5180), f32::from_bits(0x3f7ad536),
    f32::from_bits(0x3f7b52bb), f32::from_bits(0x3f7bca0d), f32::from_bits(0x3f7c3b28), f32::from_bits(0x3f7ca60a), f32::from_bits(0x3f7d0ab0),
    f32::from_bits(0x3f7d6918), f32::from_bits(0x3f7dc13f), f32::from_bits(0x3f7e1324), f32::from_bits(0x3f7e5ec3), f32::from_bits(0x3f7ea41c),
    f32::from_bits(0x3f7ee32c), f32::from_bits(0x3f7f1bf2), f32::from_bits(0x3f7f4e6d), f32::from_bits(0x3f7f7a9c), f32::from_bits(0x3f7fa07c),
    f32::from_bits(0x3f7fc00e), f32::from_bits(0x3f7fd951), f32::from_bits(0x3f7fec43), f32::from_bits(0x3f7ff8e5), f32::from_bits(0x3f7fff36),
    f32::from_bits(0x3f7fff36), f32::from_bits(0x3f7ff8e5), f32::from_bits(0x3f7fec43), f32::from_bits(0x3f7fd951), f32::from_bits(0x3f7fc00e),
    f32::from_bits(0x3f7fa07c), f32::from_bits(0x3f7f7a9c), f32::from_bits(0x3f7f4e6d), f32::from_bits(0x3f7f1bf2), f32::from_bits(0x3f7ee32c),
    f32::from_bits(0x3f7ea41c), f32::from_bits(0x3f7e5ec3), f32::from_bits(0x3f7e1324), f32::from_bits(0x3f7dc13f), f32::from_bits(0x3f7d6918),
    f32::from_bits(0x3f7d0ab0), f32::from_bits(0x3f7ca60a), f32::from_bits(0x3f7c3b28), f32::from_bits(0x3f7bca0d), f32::from_bits(0x3f7b52bb),
    f32::from_bits(0x3f7ad536), f32::from_bits(0x3f7a5180), f32::from_bits(0x3f79c79d), f32::from_bits(0x3f793791), f32::from_bits(0x3f78a15e),
    f32::from_bits(0x3f780509), f32::from_bits(0x3f776296), f32::from_bits(0x3f76ba07), f32::from_bits(0x3f760b62), f32::from_bits(0x3f7556ac),
    f32::from_bits(0x3f749be7), f32::from_bits(0x3f73db19), f32::from_bits(0x3f731447), f32::from_bits(0x3f724776), f32::from_bits(0x3f7174aa),
    f32::from_bits(0x3f709be9), f32::from_bits(0x3f6fbd39), f32::from_bits(0x3f6ed89e), f32::from_bits(0x3f6dee1e), f32::from_bits(0x3f6cfdbf),
    f32::from_bits(0x3f6c0788), f32::from_bits(0x3f6b0b7e), f32::from_bits(0x3f6a09a7), f32::from_bits(0x3f690209), f32::from_bits(0x3f67f4ac),
    f32::from_bits(0x3f66e196), f32::from_bits(0x3f65c8cd), f32::from_bits(0x3f64aa59), f32::from_bits(0x3f638641), f32::from_bits(0x3f625c8b),
    f32::from_bits(0x3f612d40), f32::from_bits(0x3f5ff866), f32::from_bits(0x3f5ebe05), f32::from_bits(0x3f5d7e26), f32::from_bits(0x3f5c38d0),
    f32::from_bits(0x3f5aee0a), f32::from_bits(0x3f599dde), f32::from_bits(0x3f584853), f32::from_bits(0x3f56ed72), f32::from_bits(0x3f558d43),
    f32::from_bits(0x3f5427cf), f32::from_bits(0x3f52bd20), f32::from_bits(0x3f514d3d), f32::from_bits(0x3f4fd830), f32::from_bits(0x3f4e5e02),
    f32::from_bits(0x3f4cdebd), f32::from_bits(0x3f4b5a6a), f32::from_bits(0x3f49d112), f32::from_bits(0x3f4842c0), f32::from_bits(0x3f46af7c),
    f32::from_bits(0x3f451752), f32::from_bits(0x3f437a4a), f32::from_bits(0x3f41d870), f32::from_bits(0x3f4031ce), f32::from_bits(0x3f3e866d),
    f32::from_bits(0x3f3cd659), f32::from_bits(0x3f3b219d), f32::from_bits(0x3f396842), f32::from_bits(0x3f37aa54), f32::from_bits(0x3f35e7de),
    f32::from_bits(0x3f3420eb), f32::from_bits(0x3f325586), f32::from_bits(0x3f3085bb), f32::from_bits(0x3f2eb194), f32::from_bits(0x3f2cd91f),
    f32::from_bits(0x3f2afc65), f32::from_bits(0x3f291b74), f32::from_bits(0x3f273656), f32::from_bits(0x3f254d18), f32::from_bits(0x3f235fc6),
    f32::from_bits(0x3f216e6c), f32::from_bits(0x3f1f7916), f32::from_bits(0x3f1d7fd1), f32::from_bits(0x3f1b82a9), f32::from_bits(0x3f1981ab),
    f32::from_bits(0x3f177ce4), f32::from_bits(0x3f15745f), f32::from_bits(0x3f13682a), f32::from_bits(0x3f115853), f32::from_bits(0x3f0f44e5),
    f32::from_bits(0x3f0d2dee), f32::from_bits(0x3f0b137c), f32::from_bits(0x3f08f59b), f32::from_bits(0x3f06d459), f32::from_bits(0x3f04afc3),
    f32::from_bits(0x3f0287e7), f32::from_bits(0x3f005cd3), f32::from_bits(0x3efc5d27), f32::from_bits(0x3ef7fa6f), f32::from_bits(0x3ef39198),
    f32::from_bits(0x3eef22bf), f32::from_bits(0x3eeaadff), f32::from_bits(0x3ee63375), f32::from_bits(0x3ee1b33d), f32::from_bits(0x3edd2d73),
    f32::from_bits(0x3ed8a234), f32::from_bits(0x3ed4119d), f32::from_bits(0x3ecf7bca), f32::from_bits(0x3ecae0d9), f32::from_bits(0x3ec640e6),
    f32::from_bits(0x3ec19c0f), f32::from_bits(0x3ebcf271), f32::from_bits(0x3eb8442a), f32::from_bits(0x3eb39156), f32::from_bits(0x3eaeda15),
    f32::from_bits(0x3eaa1e82), f32::from_bits(0x3ea55ebe), f32::from_bits(0x3ea09ae5), f32::from_bits(0x3e9bd315), f32::from_bits(0x3e97076d),
    f32::from_bits(0x3e92380b), f32::from_bits(0x3e8d650e), f32::from_bits(0x3e888e93), f32::from_bits(0x3e83b4ba), f32::from_bits(0x3e7daf42),
    f32::from_bits(0x3e73eecd), f32::from_bits(0x3e6a2854), f32::from_bits(0x3e605c13), f32::from_bits(0x3e568a4a), f32::from_bits(0x3e4cb335),
    f32::from_bits(0x3e42d713), f32::from_bits(0x3e38f623), f32::from_bits(0x3e2f10a2), f32::from_bits(0x3e2526d0), f32::from_bits(0x3e1b38ea),
    f32::from_bits(0x3e114730), f32::from_bits(0x3e0751e0), f32::from_bits(0x3dfab273), f32::from_bits(0x3de6baf6), f32::from_bits(0x3dd2bdc8),
    f32::from_bits(0x3dbebb67), f32::from_bits(0x3daab451), f32::from_bits(0x3d96a905), f32::from_bits(0x3d829a01), f32::from_bits(0x3d5d0f88),
    f32::from_bits(0x3d34e59a), f32::from_bits(0x3d0cb735), f32::from_bits(0x3cc90ab0), f32::from_bits(0x3c7143fe), f32::from_bits(0x3ba0d951),
];

/// Feature extraction state.
// Upstream C: dnn/osce_structs.h:OSCEFeatureState
#[derive(Clone, derive_more::Debug)]
pub(crate) struct OsceFeatureState {
    pub numbits_smooth: f32,
    pub pitch_hangover_count: usize,
    pub last_lag: usize,
    pub last_type: SignalType,
    #[debug(skip)]
    pub signal_history: [f32; OSCE_FEATURES_MAX_HISTORY],
    pub reset: u8,
}

impl OsceFeatureState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub(crate) const ZERO: Self = Self {
        numbits_smooth: 0.0,
        pitch_hangover_count: 0,
        last_lag: 0,
        last_type: SignalType::NoVoiceActivity,
        signal_history: [0.0; OSCE_FEATURES_MAX_HISTORY],
        reset: 0,
    };

    /// Returns `lag` for voiced speech, and [`OSCE_NO_PITCH_VALUE`] otherwise.
    // Upstream C: dnn/osce_features.c:pitch_postprocessing
    fn postprocess_pitch(&mut self, lag: usize, signal_type: SignalType) -> usize {
        let new_lag;
        if signal_type != SignalType::Voiced {
            new_lag = OSCE_NO_PITCH_VALUE;
            self.pitch_hangover_count = 0;
        } else {
            new_lag = lag;
            self.last_lag = lag;
            self.pitch_hangover_count = 0;
        }
        self.last_type = signal_type;
        debug_assert!(new_lag != 0);
        new_lag
    }

    /// Calculates OSCE features from a decoded SILK frame.
    ///
    /// `xq` is decoded speech (i16), `pred_coef_q12` has `lpc_order`
    /// coefficients for each pair of subframes, `pitch_l` is per-subframe pitch
    /// lags, `ltp_coef_q14` has 5 coefficients for each subframe, `gains_q16`
    /// is per-subframe gains, and `num_bits` is the size of the SILK payload in
    /// bits.
    ///
    /// `features` receives [`OSCE_FEATURE_DIM`] input features for each
    /// subframe, `numbits` receives `num_bits` and its smoothed value, and
    /// `periods` receives the pitch lags on subframe basis.
    // Upstream C: dnn/osce_features.c:osce_calculate_features
    #[allow(clippy::too_many_arguments, reason = "mirrors the C function")]
    pub(crate) fn calculate_features(
        &mut self,
        num_subframes: usize,
        lpc_order: usize,
        signal_type: SignalType,
        pred_coef_q12: &[&[i16]],
        pitch_l: &[usize],
        ltp_coef_q14: &[i16],
        gains_q16: &[i32],
        xq: &[i16],
        num_bits: i32,
        features: &mut [f32],
        numbits: &mut [f32],
        periods: &mut [usize],
    ) {
        let num_samples = num_subframes * 80;

        // Smooth bit count
        self.numbits_smooth = 0.9 * self.numbits_smooth + 0.1 * num_bits as f32;
        numbits[0] = num_bits as f32;
        numbits[1] = self.numbits_smooth;

        let mut buffer = [0.0f32; OSCE_FEATURES_MAX_HISTORY + OSCE_MAX_FEATURE_FRAMES * 80];
        let buffer = &mut buffer[..OSCE_FEATURES_MAX_HISTORY + num_samples];
        for n in 0..num_samples {
            buffer[OSCE_FEATURES_MAX_HISTORY + n] = f32::from(xq[n]) / (1 << 15) as f32;
        }
        buffer[..OSCE_FEATURES_MAX_HISTORY]
            .copy_from_slice(&self.signal_history[..OSCE_FEATURES_MAX_HISTORY]);

        for k in 0..num_subframes {
            let base = k * OSCE_FEATURE_DIM;
            let frame_offset = OSCE_FEATURES_MAX_HISTORY + k * 80;
            features[base..base + OSCE_FEATURE_DIM].fill(0.0);

            // Clean spectrum from LPCs (update every other frame)
            if k % 2 == 0 {
                calculate_log_spectrum_from_lpc(
                    &mut features[base + OSCE_CLEAN_SPEC_START..],
                    pred_coef_q12[k >> 1],
                    lpc_order,
                );
            } else {
                let prev_start = (k - 1) * OSCE_FEATURE_DIM + OSCE_CLEAN_SPEC_START;
                let dst_start = base + OSCE_CLEAN_SPEC_START;
                for i in 0..OSCE_CLEAN_SPEC_LENGTH {
                    features[dst_start + i] = features[prev_start + i];
                }
            }

            // Noisy cepstrum from signal (update every other frame)
            if k % 2 == 0 {
                let sig_start = frame_offset - 160;
                calculate_cepstrum(
                    &mut features[base + OSCE_NOISY_CEPSTRUM_START..],
                    &buffer[sig_start..sig_start + OSCE_SPEC_WINDOW_SIZE],
                );
            } else {
                let prev_start = (k - 1) * OSCE_FEATURE_DIM + OSCE_NOISY_CEPSTRUM_START;
                let dst_start = base + OSCE_NOISY_CEPSTRUM_START;
                for i in 0..OSCE_NOISY_CEPSTRUM_LENGTH {
                    features[dst_start + i] = features[prev_start + i];
                }
            }

            // Pitch postprocessing
            periods[k] = self.postprocess_pitch(pitch_l[k], signal_type);

            // Autocorrelation around pitch lag
            calculate_acorr(
                &mut features[base + OSCE_ACORR_START..],
                buffer,
                frame_offset,
                periods[k],
            );

            // LTP coefficients
            for i in 0..OSCE_LTP_LENGTH {
                features[base + OSCE_LTP_START + i] =
                    f32::from(ltp_coef_q14[k * OSCE_LTP_LENGTH + i]) / (1 << 14) as f32;
            }

            // Frame gain — C: log(gain / 65536 + 1e-9f) — log() is double precision
            let gain_val = f64::from(gains_q16[k] as f32 / (1u32 << 16) as f32 + 1e-9);
            features[base + OSCE_LOG_GAIN_START] = float::log(hint::black_box(gain_val)) as f32;
        }

        // Buffer update
        self.signal_history[..OSCE_FEATURES_MAX_HISTORY]
            .copy_from_slice(&buffer[num_samples..num_samples + OSCE_FEATURES_MAX_HISTORY]);
    }
}

impl Default for OsceFeatureState {
    fn default() -> Self {
        Self::ZERO
    }
}

/// BWE feature extraction state.
// Upstream C: dnn/osce_structs.h:OSCEBWEFeatureState
#[derive(Clone, derive_more::Debug)]
pub struct OsceBweFeatureState {
    #[debug(skip)]
    pub signal_history: [f32; OSCE_BWE_HALF_WINDOW_SIZE],
    #[debug(skip)]
    pub last_spec: [f32; 2 * OSCE_BWE_MAX_INSTAFREQ_BIN + 2],
}

impl OsceBweFeatureState {
    /// The zeroed state, for clearing a state in place without a stack temporary.
    pub const ZERO: Self = Self {
        signal_history: [0.0; OSCE_BWE_HALF_WINDOW_SIZE],
        last_spec: [0.0; 2 * OSCE_BWE_MAX_INSTAFREQ_BIN + 2],
    };

    /// Calculates the BWE features: the log magnitude spectrum and the instantaneous frequency.
    // Upstream C: dnn/osce_features.c:osce_bwe_calculate_features
    pub fn calculate_features(&mut self, features: &mut [f32], xq: &[i16], num_samples: usize) {
        debug_assert!(num_samples.is_multiple_of(OSCE_BWE_HALF_WINDOW_SIZE));
        // `forward_transform` is a 320-point FFT.
        debug_assert_eq!(OSCE_BWE_WINDOW_SIZE, 320);

        let osce_window = &OSCE_WINDOW;
        let num_frames = num_samples / OSCE_BWE_HALF_WINDOW_SIZE;

        for frame in 0..num_frames {
            let feat_offset = frame * OSCE_BWE_FEATURE_DIM;
            // Clear feature vector for this frame
            for v in features[feat_offset..feat_offset + OSCE_BWE_FEATURE_DIM].iter_mut() {
                *v = 0.0;
            }

            let lmspec_offset = feat_offset;
            let instafreq_offset = feat_offset + OSCE_BWE_NUM_BANDS;
            let x = &xq[frame * OSCE_BWE_HALF_WINDOW_SIZE..];

            // Build analysis window: [history | new samples]
            let mut buffer = [0.0f32; OSCE_BWE_WINDOW_SIZE];
            buffer[..OSCE_BWE_HALF_WINDOW_SIZE].copy_from_slice(&self.signal_history);
            for n in 0..OSCE_BWE_HALF_WINDOW_SIZE {
                buffer[n + OSCE_BWE_HALF_WINDOW_SIZE] = f32::from(x[n]) / (1u32 << 15) as f32;
            }

            // Update signal history
            self.signal_history
                .copy_from_slice(&buffer[OSCE_BWE_HALF_WINDOW_SIZE..]);

            // Apply window
            for n in 0..OSCE_BWE_WINDOW_SIZE {
                buffer[n] *= osce_window[n];
            }

            // DFT
            let mut fft_buffer = [Complex32 { re: 0.0, im: 0.0 }; OSCE_BWE_WINDOW_SIZE];
            forward_transform(&mut fft_buffer, &buffer);

            // Instantaneous frequency
            let mut spec = [0.0f32; 2 * OSCE_BWE_MAX_INSTAFREQ_BIN + 2];
            for k in 0..=OSCE_BWE_MAX_INSTAFREQ_BIN {
                // Upstream's `1e-9` here is a double, so the sum rounds once from double.
                spec[2 * k] =
                    (f64::from(OSCE_BWE_WINDOW_SIZE as f32 * fft_buffer[k].re) + 1e-9) as f32;
                spec[2 * k + 1] = OSCE_BWE_WINDOW_SIZE as f32 * fft_buffer[k].im;

                let re1 = spec[2 * k];
                let im1 = spec[2 * k + 1];
                let re2 = self.last_spec[2 * k];
                let im2 = self.last_spec[2 * k + 1];
                let aux_r = re1 * re2 + im1 * im2;
                let aux_i = im1 * re2 - re1 * im2;
                // C uses double-precision sqrt
                let aux_abs = float::sqrt(f64::from(aux_r * aux_r + aux_i * aux_i)) as f32;
                let denom = f64::from(aux_abs) + 1e-9;
                features[instafreq_offset + k] = (f64::from(aux_r) / denom) as f32;
                features[instafreq_offset + k + OSCE_BWE_MAX_INSTAFREQ_BIN + 1] =
                    (f64::from(aux_i) / denom) as f32;
            }

            // ERB-scale magnitude spectrogram
            let mut mag_spec = [0.0f32; OSCE_SPEC_NUM_FREQS];
            for k in 0..OSCE_SPEC_NUM_FREQS {
                // C uses double-precision sqrt
                mag_spec[k] = (OSCE_BWE_WINDOW_SIZE as f64
                    * float::sqrt(f64::from(
                        fft_buffer[k].re * fft_buffer[k].re + fft_buffer[k].im * fft_buffer[k].im,
                    ))) as f32;
            }

            apply_filterbank(
                &mut features[lmspec_offset..lmspec_offset + OSCE_BWE_NUM_BANDS],
                &mag_spec,
                &CENTER_BINS_BWE,
                &BAND_WEIGHTS_BWE,
                OSCE_BWE_NUM_BANDS,
            );

            for k in 0..OSCE_BWE_NUM_BANDS {
                // Upstream adds the double `1e-9` and takes the log in double.
                let val = f64::from(features[lmspec_offset + k]) + 1e-9;
                features[lmspec_offset + k] = float::log(val) as f32;
            }

            // Update instafreq buffer
            self.last_spec.copy_from_slice(&spec);
        }
    }
}

impl Default for OsceBweFeatureState {
    fn default() -> Self {
        Self::ZERO
    }
}

// ========== Feature Extraction ==========

/// Applies a filterbank of `num_bands` triangular bands to the spectrum `x_in`.
// Upstream C: dnn/osce_features.c:apply_filterbank
fn apply_filterbank(
    x_out: &mut [f32],
    x_in: &[f32],
    center_bins: &[usize],
    band_weights: &[f32],
    num_bands: usize,
) {
    x_out[0] = 0.0;
    for b in 0..num_bands - 1 {
        x_out[b + 1] = 0.0;
        for (i, &x_in_i) in x_in
            .iter()
            .enumerate()
            .take(center_bins[b + 1])
            .skip(center_bins[b])
        {
            let frac =
                (center_bins[b + 1] - i) as f32 / (center_bins[b + 1] - center_bins[b]) as f32;
            x_out[b] += band_weights[b] * frac * x_in_i;
            x_out[b + 1] += band_weights[b + 1] * (1.0 - frac) * x_in_i;
        }
    }
    x_out[num_bands - 1] += band_weights[num_bands - 1] * x_in[center_bins[num_bands - 1]];
}

/// Computes the one-sided magnitude spectrum of 320 samples.
// Upstream C: dnn/osce_features.c:mag_spec_320_onesided
fn mag_spec_320_onesided(out: &mut [f32], input: &[f32]) {
    let mut buffer = [Complex32 { re: 0.0, im: 0.0 }; OSCE_SPEC_NUM_FREQS];
    forward_transform(&mut buffer, input);
    for k in 0..OSCE_SPEC_NUM_FREQS {
        // C: OSCE_SPEC_WINDOW_SIZE * sqrt(re*re + im*im) — entire expression in double
        let mag_sq = buffer[k].re * buffer[k].re + buffer[k].im * buffer[k].im;
        out[k] = (OSCE_SPEC_WINDOW_SIZE as f64 * float::sqrt(f64::from(mag_sq))) as f32;
    }
}

/// Calculates the log of the LPC spectrum `1 / |A|` in bands, scaled by 0.3.
// Upstream C: dnn/osce_features.c:calculate_log_spectrum_from_lpc
fn calculate_log_spectrum_from_lpc(spec: &mut [f32], a_q12: &[i16], lpc_order: usize) {
    let mut buffer = [0.0f32; OSCE_SPEC_WINDOW_SIZE];
    buffer[0] = 1.0;
    for i in 0..lpc_order {
        buffer[i + 1] = -f32::from(a_q12[i]) / (1 << 12) as f32;
    }

    // C: mag_spec_320_onesided(buffer, buffer) — in-place
    let mut mag = [0.0f32; OSCE_SPEC_NUM_FREQS];
    mag_spec_320_onesided(&mut mag, &buffer);

    for mag_i in mag.iter_mut().take(OSCE_SPEC_NUM_FREQS) {
        *mag_i = 1.0 / (*mag_i + 1e-9);
    }

    let mut filtered = [0.0f32; OSCE_CLEAN_SPEC_NUM_BANDS];
    apply_filterbank(
        &mut filtered,
        &mag,
        &CENTER_BINS_CLEAN,
        &BAND_WEIGHTS_CLEAN,
        OSCE_CLEAN_SPEC_NUM_BANDS,
    );

    for i in 0..OSCE_CLEAN_SPEC_NUM_BANDS {
        // C: 0.3f * log(spec[i] + 1e-9f) — 0.3f promoted to double, entire expr in double
        // black_box is a precaution against a vector version of ln(), which could round
        // differently.
        let val = f64::from(filtered[i] + 1e-9);
        spec[i] = (f64::from(0.3f32) * float::log(hint::black_box(val))) as f32;
    }
}

/// Calculates the cepstrum of 320 samples from 18 bands.
// Upstream C: dnn/osce_features.c:calculate_cepstrum
fn calculate_cepstrum(cepstrum: &mut [f32], signal: &[f32]) {
    let osce_window = &OSCE_WINDOW;
    let buffer: [f32; OSCE_SPEC_WINDOW_SIZE] = array::from_fn(|n| osce_window[n] * signal[n]);

    let mut mag = [0.0f32; OSCE_SPEC_NUM_FREQS + 3 + OSCE_NOISY_SPEC_NUM_BANDS];
    mag_spec_320_onesided(&mut mag, &buffer);

    let mut spec = [0.0f32; OSCE_NOISY_SPEC_NUM_BANDS];
    apply_filterbank(
        &mut spec,
        &mag,
        &CENTER_BINS_NOISY,
        &BAND_WEIGHTS_NOISY,
        OSCE_NOISY_SPEC_NUM_BANDS,
    );

    for spec_n in spec.iter_mut().take(OSCE_NOISY_SPEC_NUM_BANDS) {
        // C: log(spec[n] + 1e-9f) — log() is double precision
        // black_box is a precaution against a vector version of ln(), which could round
        // differently.
        let val = f64::from(*spec_n + 1e-9);
        *spec_n = float::log(hint::black_box(val)) as f32;
    }

    // DCT-II (orthonormal) — uses the same dct function from spectrum.rs
    debug_assert_eq!(OSCE_NOISY_SPEC_NUM_BANDS, NB_BANDS);
    dct(cepstrum, &spec);
}

/// Calculates the normalized autocorrelation at the lags `lag + 2` down to `lag - 2`.
// Upstream C: dnn/osce_features.c:calculate_acorr
fn calculate_acorr(acorr: &mut [f32], signal: &[f32], signal_offset: usize, lag: usize) {
    for k in 0..5 {
        let mut xx = 0.0f32;
        let mut xy = 0.0f32;
        let mut yy = 0.0f32;
        for n in 0..80 {
            let x = signal[signal_offset + n];
            let y = signal[signal_offset + n + k - 2 - lag];
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        // C: xy / sqrt(xx * yy + 1e-9f) — xy promoted to double, entire expr in double
        acorr[k] = (f64::from(xy) / float::sqrt(f64::from(xx * yy + 1e-9))) as f32;
    }
}

/// Cross-fades from `x_in` to `x_enhanced` over 10 ms at 16 kHz.
// Upstream C: dnn/osce_features.c:osce_cross_fade_10ms
pub(crate) fn cross_fade_10ms(x_enhanced: &mut [f32], x_in: &[f32], length: usize) {
    debug_assert!(length >= 160);
    let window = &OSCE_WINDOW;
    for i in 0..160 {
        x_enhanced[i] = window[i] * x_enhanced[i] + (1.0 - window[i]) * x_in[i];
    }
}

// BWE filterbank tables (from osce_features.c)

const CENTER_BINS_BWE: [usize; 32] = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110,
    115, 120, 125, 130, 135, 140, 145, 150, 160,
];

const BAND_WEIGHTS_BWE: [f32; 32] = [
    0.333333333,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.200000000,
    0.133333333,
    0.181818182,
];

/// Cross-fades from `x_fadeout` to `x_fadein` over 10 ms at 48 kHz.
///
/// `x_fadein` receives the result. One of the signals is the BWE output and the
/// other one the resampled signal.
// Upstream C: dnn/osce_features.c:osce_bwe_cross_fade_10ms
pub(crate) fn cross_fade_10ms_i16(x_fadein: &mut [i16], x_fadeout: &[i16], length: usize) {
    debug_assert!(length >= 480);
    let osce_window = &OSCE_WINDOW;
    let f = 1.0f32 / 3.0;
    for i in 0..160 {
        let diff = if i == 159 {
            0.0
        } else {
            osce_window[i + 1] - osce_window[i]
        };
        let mut w_curr = osce_window[i];
        x_fadein[3 * i] = (w_curr * f32::from(x_fadein[3 * i])
            + (1.0 - w_curr) * f32::from(x_fadeout[3 * i])
            + 0.5) as i16;
        w_curr += diff * f;
        x_fadein[3 * i + 1] = (w_curr * f32::from(x_fadein[3 * i + 1])
            + (1.0 - w_curr) * f32::from(x_fadeout[3 * i + 1])
            + 0.5) as i16;
        w_curr += diff * f;
        x_fadein[3 * i + 2] = (w_curr * f32::from(x_fadein[3 * i + 2])
            + (1.0 - w_curr) * f32::from(x_fadeout[3 * i + 2])
            + 0.5) as i16;
    }
}
