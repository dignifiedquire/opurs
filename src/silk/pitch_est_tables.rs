//! Pitch estimation tables.
//!
//! Upstream C: `silk/pitch_est_tables.c`

pub(crate) const PE_NB_CBKS_STAGE3_MIN: i32 = 16;
pub(crate) const PE_NB_CBKS_STAGE3_MID: i32 = 24;
pub(crate) const PE_NB_CBKS_STAGE3_MAX: usize = 34;
pub(crate) const PE_NB_CBKS_STAGE3_10MS: usize = 12;
pub(crate) const PE_NB_STAGE3_LAGS: i32 = 5;
pub(crate) const PE_NB_CBKS_STAGE2_EXT: usize = 11;
pub(crate) const PE_NB_CBKS_STAGE2_10MS: usize = 3;
pub(crate) const PE_MAX_NB_SUBFR: usize = 4;
pub(crate) const PE_MAX_NB_SUBFR_OVER_2: usize = PE_MAX_NB_SUBFR / 2;
pub(crate) const PE_SUBFR_LENGTH_MS: i32 = 5;
pub(crate) const PE_LTP_MEM_LENGTH_MS: i32 = 4 * PE_SUBFR_LENGTH_MS;
pub(crate) const PE_MAX_LAG_MS: i32 = 18;
pub(crate) const PE_MIN_LAG_MS: i32 = 2;
pub(crate) const PE_NB_CBKS_STAGE2: i32 = 3;

pub(crate) const SILK_PE_MIN_COMPLEX: i32 = 0;
pub(crate) const SILK_PE_MID_COMPLEX: i32 = 1;
pub(crate) const SILK_PE_MAX_COMPLEX: usize = 2;

pub(crate) const PE_SHORTLAG_BIAS: f32 = 0.2f32;
pub(crate) const PE_PREVLAG_BIAS: f32 = 0.2f32;
pub(crate) const PE_FLATCONTOUR_BIAS: f32 = 0.05f32;

pub(crate) const SILK_CB_LAGS_STAGE2_10_MS: [i8; PE_MAX_NB_SUBFR / 2 * 3] = [0, 1, 0, 0, 0, 1];
pub(crate) const SILK_CB_LAGS_STAGE3_10_MS: [i8; PE_MAX_NB_SUBFR / 2 * 12] = [
    0, 0, 1, -1, 1, -1, 2, -2, 2, -2, 3, -3, 0, 1, 0, 1, -1, 2, -1, 2, -2, 3, -2, 3,
];
pub(crate) const SILK_LAG_RANGE_STAGE3_10_MS: [[i8; 2]; PE_MAX_NB_SUBFR / 2] = [[-3, 7], [-2, 7]];
pub(crate) const SILK_CB_LAGS_STAGE2: [i8; PE_MAX_NB_SUBFR * PE_NB_CBKS_STAGE2_EXT] = [
    0, 2, -1, -1, -1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0,
    0, 0, 0, -1, 2, 1, 0, 1, 1, 0, 0, -1, -1,
];
pub(crate) const SILK_CB_LAGS_STAGE3: [i8; PE_MAX_NB_SUBFR * PE_NB_CBKS_STAGE3_MAX] = [
    0, 0, 1, -1, 0, 1, -1, 0, -1, 1, -2, 2, -2, -2, 2, -3, 2, 3, -3, -4, 3, -4, 4, 4, -5, 5, -6,
    -5, 6, -7, 6, 5, 8, -9, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 1, -1, 0, 1, -1, -1, 1, -1,
    2, 1, -1, 2, -2, -2, 2, -2, 2, 2, 3, -3, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, -1, 1, 0, 0,
    2, 1, -1, 2, -1, -1, 2, -1, 2, 2, -1, 3, -2, -2, -2, 3, 0, 1, 0, 0, 1, 0, 1, -1, 2, -1, 2, -1,
    2, 3, -2, 3, -2, -2, 4, 4, -3, 5, -3, -4, 6, -4, 6, 5, -5, 8, -6, -5, -7, 9,
];
pub(crate) const SILK_LAG_RANGE_STAGE3: [[[i8; 2]; PE_MAX_NB_SUBFR]; SILK_PE_MAX_COMPLEX + 1] = [
    [[-5, 8], [-1, 6], [-1, 6], [-4, 10]],
    [[-6, 10], [-2, 6], [-1, 6], [-5, 10]],
    [[-9, 12], [-3, 7], [-2, 7], [-7, 13]],
];
pub(crate) const SILK_NB_CBK_SEARCHS_STAGE3: [i8; SILK_PE_MAX_COMPLEX + 1] = [
    PE_NB_CBKS_STAGE3_MIN as i8,
    PE_NB_CBKS_STAGE3_MID as i8,
    PE_NB_CBKS_STAGE3_MAX as i8,
];
