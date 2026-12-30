//! Pitch lags and their contours.
// Upstream C: `silk/decode_pitch.c`
// Upstream C: `silk/tables_pitch_lag.c`
// Upstream C: `silk/pitch_est_tables.c`

use bytemuck::Zeroable;

use crate::silk::{
    constants::MAX_NB_SUBFR,
    fixed_point::limit,
    indices::{UNIFORM4_ICDF, UNIFORM6_ICDF, UNIFORM8_ICDF},
};

pub(crate) const PITCH_LAG_ICDF: [u8; 32] = [
    253, 250, 244, 233, 212, 182, 150, 131, 120, 110, 98, 85, 72, 60, 49, 40, 32, 25, 19, 15, 13,
    11, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
];

pub(crate) const PITCH_DELTA_ICDF: [u8; 21] = [
    210, 208, 206, 203, 199, 193, 183, 168, 142, 104, 74, 52, 37, 27, 20, 14, 10, 6, 4, 2, 0,
];

pub(crate) const PITCH_CONTOUR_ICDF: [u8; 34] = [
    223, 201, 183, 167, 152, 138, 124, 111, 98, 88, 79, 70, 62, 56, 50, 44, 39, 35, 31, 27, 24, 21,
    18, 16, 14, 12, 10, 8, 6, 4, 3, 2, 1, 0,
];

pub(crate) const PITCH_CONTOUR_NB_ICDF: [u8; 11] = [188, 176, 155, 138, 119, 97, 67, 43, 26, 10, 0];

pub(crate) const PITCH_CONTOUR_10_MS_ICDF: [u8; 12] =
    [165, 119, 80, 61, 47, 35, 27, 20, 14, 9, 4, 0];

pub(crate) const PITCH_CONTOUR_10_MS_NB_ICDF: [u8; 3] = [113, 63, 0];

const PE_NB_CBKS_STAGE3_MIN: usize = 16;
const PE_NB_CBKS_STAGE3_MID: usize = 24;
pub(crate) const PE_NB_CBKS_STAGE3_MAX: usize = 34;
pub(crate) const PE_NB_CBKS_STAGE3_10MS: usize = 12;
pub(crate) const PE_NB_STAGE3_LAGS: usize = 5;
pub(crate) const PE_NB_CBKS_STAGE2_EXT: usize = 11;
pub(crate) const PE_NB_CBKS_STAGE2_10MS: usize = 3;
pub(crate) const PE_MAX_NB_SUBFR: usize = 4;
const PE_MAX_NB_SUBFR_OVER_2: usize = PE_MAX_NB_SUBFR / 2;
pub(crate) const PE_SUBFR_LENGTH_MS: usize = 5;
pub(crate) const PE_LTP_MEM_LENGTH_MS: usize = 4 * PE_SUBFR_LENGTH_MS;
/// 18 ms, a pitch of 56 Hz.
pub(crate) const PE_MAX_LAG_MS: usize = 18;
/// 2 ms, a pitch of 500 Hz.
pub(crate) const PE_MIN_LAG_MS: usize = 2;
pub(crate) const PE_NB_CBKS_STAGE2: usize = 3;
/// Penalty of a lag per subframe and octave, for logarithmic weighting.
///
/// It is in units of the normalized correlation.
pub(crate) const PE_SHORTLAG_BIAS: f32 = 0.2f32;
/// Largest penalty per subframe for the distance to the last lag, for logarithmic weighting.
///
/// It is scaled with the normalized correlation of the previous frame.
pub(crate) const PE_PREVLAG_BIAS: f32 = 0.2f32;
pub(crate) const PE_FLATCONTOUR_BIAS: f32 = 0.05f32;
pub(crate) const CB_LAGS_STAGE2_10_MS: [i8; PE_MAX_NB_SUBFR / 2 * 3] = [0, 1, 0, 0, 0, 1];

pub(crate) const CB_LAGS_STAGE3_10_MS: [i8; PE_MAX_NB_SUBFR / 2 * 12] = [
    0, 0, 1, -1, 1, -1, 2, -2, 2, -2, 3, -3, 0, 1, 0, 1, -1, 2, -1, 2, -2, 3, -2, 3,
];

pub(crate) const LAG_RANGE_STAGE3_10_MS: [[i8; 2]; PE_MAX_NB_SUBFR / 2] = [[-3, 7], [-2, 7]];

pub(crate) const CB_LAGS_STAGE2: [i8; PE_MAX_NB_SUBFR * PE_NB_CBKS_STAGE2_EXT] = [
    0, 2, -1, -1, -1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 0, 0, -1, 2, 1, 0, 1, 1, 0, 0, -1, -1,
];

pub(crate) const CB_LAGS_STAGE3: [i8; PE_MAX_NB_SUBFR * PE_NB_CBKS_STAGE3_MAX] = [
    0, 0, 1, -1, 0, 1, -1, 0, -1, 1, -2, 2, -2, -2, 2, -3, 2, 3, -3, -4, 3, -4, 4, 4, -5, 5, -6,
    -5, 6, -7, 6, 5, 8, -9, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 1, -1, 0, 1, -1, -1, 1, -1,
    2, 1, -1, 2, -2, -2, 2, -2, 2, 2, 3, -3, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, -1, 1, 0, 0,
    2, 1, -1, 2, -1, -1, 2, -1, 2, 2, -1, 3, -2, -2, -2, 3, 0, 1, 0, 0, 1, 0, 1, -1, 2, -1, 2, -1,
    2, 3, -2, 3, -2, -2, 4, 4, -3, 5, -3, -4, 6, -4, 6, 5, -5, 8, -6, -5, -7, 9,
];

/// First and last of the lags to search in stage 3, relative to the start lag.
///
/// The rows are for the values of [`PitchComplexity`] and the subframes.
pub(crate) const LAG_RANGE_STAGE3: [[[i8; 2]; PE_MAX_NB_SUBFR]; PitchComplexity::COUNT] = [
    [[-5, 8], [-1, 6], [-1, 6], [-4, 10]],
    [[-6, 10], [-2, 6], [-1, 6], [-5, 10]],
    [[-9, 12], [-3, 7], [-2, 7], [-7, 13]],
];

pub(crate) const NB_CBK_SEARCHS_STAGE3: [i8; PitchComplexity::COUNT] = [
    PE_NB_CBKS_STAGE3_MIN as i8,
    PE_NB_CBKS_STAGE3_MID as i8,
    PE_NB_CBKS_STAGE3_MAX as i8,
];

/// Complexity setting of the pitch search, where `Max` is the highest.
// Upstream C: silk/pitch_est_defines.h:SILK_PE_MIN_COMPLEX
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Zeroable)]
#[repr(u8)]
pub enum PitchComplexity {
    #[default]
    Min,
    Mid,
    Max,
}

impl PitchComplexity {
    const COUNT: usize = Self::Max as usize + 1;
}

/// Returns the distribution of the contour of the pitch lags in a frame of `nb_subfr` subframes.
// Upstream C: silk/control_codec.c:silk_setup_fs
#[must_use]
pub(crate) fn pitch_contour_icdf(fs_khz: usize, nb_subfr: usize) -> &'static [u8] {
    match (fs_khz == 8, nb_subfr == MAX_NB_SUBFR) {
        (true, true) => &PITCH_CONTOUR_NB_ICDF,
        (true, false) => &PITCH_CONTOUR_10_MS_NB_ICDF,
        (false, true) => &PITCH_CONTOUR_ICDF,
        (false, false) => &PITCH_CONTOUR_10_MS_ICDF,
    }
}

/// Returns the distribution of the low bits of a pitch lag.
// Upstream C: silk/control_codec.c:silk_setup_fs
#[must_use]
pub(crate) fn pitch_lag_low_bits_icdf(fs_khz: usize) -> &'static [u8] {
    match fs_khz {
        16 => &UNIFORM8_ICDF,
        12 => &UNIFORM6_ICDF,
        _ => &UNIFORM4_ICDF,
    }
}

/// Restores the pitch lag of each subframe in samples, limited to between 2 ms and 18 ms.
///
/// `lag_index` counts from a lag of 2 ms. `contour_index` selects the offsets of
/// the subframes from the common lag.
// Upstream C: silk/decode_pitch.c:silk_decode_pitch
pub(crate) fn decode_pitch(
    lag_index: i16,
    contour_index: i8,
    pitch_lags: &mut [usize],
    fs_khz: usize,
) {
    let nb_subfr = pitch_lags.len();

    let (lag_cb_flat, ncols): (&[i8], usize) = if fs_khz == 8 {
        if nb_subfr == PE_MAX_NB_SUBFR {
            (&CB_LAGS_STAGE2, PE_NB_CBKS_STAGE2_EXT)
        } else {
            debug_assert_eq!(nb_subfr, PE_MAX_NB_SUBFR_OVER_2);
            (&CB_LAGS_STAGE2_10_MS, PE_NB_CBKS_STAGE2_10MS)
        }
    } else if nb_subfr == PE_MAX_NB_SUBFR {
        (&CB_LAGS_STAGE3, PE_NB_CBKS_STAGE3_MAX)
    } else {
        debug_assert_eq!(nb_subfr, PE_MAX_NB_SUBFR_OVER_2);
        (&CB_LAGS_STAGE3_10_MS, PE_NB_CBKS_STAGE3_10MS)
    };

    let min_lag = (PE_MIN_LAG_MS * fs_khz) as i32;
    let max_lag = (PE_MAX_LAG_MS * fs_khz) as i32;
    let lag = min_lag + i32::from(lag_index);

    for (k, out_lag) in pitch_lags.iter_mut().enumerate() {
        let lag_cb_row = &lag_cb_flat[k * ncols..][..ncols];
        let lag = lag + i32::from(lag_cb_row[contour_index as usize]);
        *out_lag = limit(lag, min_lag, max_lag) as usize;
    }
}
