//! Filters with a variable cutoff frequency.
//!
//! Upstream C: `silk/LP_variable_cutoff.c`
//! Upstream C: `silk/HP_variable_cutoff.c`
//! Upstream C: `silk/biquad_alt.c`

use crate::silk::{
    constants::{TRANSITION_FRAMES, TRANSITION_INT_NUM, TRANSITION_NA, TRANSITION_NB, TYPE_VOICED},
    encoder_state::silk_encoder_state,
    fixed_point::{silk_lin2log, silk_rshift_round, silk_sat16, silk_smlawb, silk_smulwb},
    float::encoder_state::silk_encoder_state_FLP,
    tuning_parameters::{
        VARIABLE_HP_MAX_CUTOFF_HZ, VARIABLE_HP_MAX_DELTA_FREQ, VARIABLE_HP_MIN_CUTOFF_HZ,
        VARIABLE_HP_SMTH_COEF1,
    },
};

const SILK_TRANSITION_LP_B_Q28: [[i32; TRANSITION_NB]; TRANSITION_INT_NUM] = [
    [250767114, 501534038, 250767114],
    [209867381, 419732057, 209867381],
    [170987846, 341967853, 170987846],
    [131531482, 263046905, 131531482],
    [89306658, 178584282, 89306658],
];

const SILK_TRANSITION_LP_A_Q28: [[i32; TRANSITION_NA]; TRANSITION_INT_NUM] = [
    [506393414, 239854379],
    [411067935, 169683996],
    [306733530, 116694253],
    [185807084, 77959395],
    [35497197, 57401098],
];

/// Upstream C: silk/structs.h:silk_LP_state
#[derive(Copy, Clone, derive_more::Debug, Default)]
#[repr(C)]
pub(crate) struct silk_LP_state {
    #[debug(skip)]
    pub in_lp_state: [i32; 2],
    pub transition_frame_no: i32,
    pub mode: i32,
    pub saved_fs_k_hz: i32,
}

/*
    Elliptic/Cauer filters designed with 0.1 dB passband ripple,
    80 dB minimum stopband attenuation, and
    [0.95 : 0.15 : 0.35] normalized cut off frequencies.
*/

///
/// Helper function, interpolates the filter taps
/// Upstream C: silk/LP_variable_cutoff.c:silk_LP_interpolate_filter_taps
#[inline]
fn silk_lp_interpolate_filter_taps(
    b_q28: &mut [i32; 3],
    a_q28: &mut [i32; 2],
    ind: usize,
    fac_q16: i32,
) {
    if ind < TRANSITION_INT_NUM - 1 {
        if fac_q16 > 0 {
            if fac_q16 < 32768 {
                /* fac_q16 is in range of a 16-bit int */

                /* Piece-wise linear interpolation of b and a */
                for nb in 0..TRANSITION_NB {
                    b_q28[nb] = silk_smlawb(
                        SILK_TRANSITION_LP_B_Q28[ind][nb],
                        SILK_TRANSITION_LP_B_Q28[ind + 1][nb] - SILK_TRANSITION_LP_B_Q28[ind][nb],
                        fac_q16,
                    );
                }
                for na in 0..TRANSITION_NA {
                    a_q28[na] = silk_smlawb(
                        SILK_TRANSITION_LP_A_Q28[ind][na],
                        SILK_TRANSITION_LP_A_Q28[ind + 1][na] - SILK_TRANSITION_LP_A_Q28[ind][na],
                        fac_q16,
                    );
                }
            } else {
                /* (fac_q16 - (1 << 16)) is in range of a 16-bit int */
                assert_eq!(fac_q16 - (1 << 16), silk_sat16(fac_q16 - (1 << 16)));
                /* Piece-wise linear interpolation of b and a */

                for nb in 0..TRANSITION_NB {
                    b_q28[nb] = silk_smlawb(
                        SILK_TRANSITION_LP_B_Q28[ind + 1][nb],
                        SILK_TRANSITION_LP_B_Q28[ind + 1][nb] - SILK_TRANSITION_LP_B_Q28[ind][nb],
                        fac_q16 - (1i32 << 16),
                    );
                }
                for na in 0..TRANSITION_NA {
                    a_q28[na] = silk_smlawb(
                        SILK_TRANSITION_LP_A_Q28[ind + 1][na],
                        SILK_TRANSITION_LP_A_Q28[ind + 1][na] - SILK_TRANSITION_LP_A_Q28[ind][na],
                        fac_q16 - (1i32 << 16),
                    );
                }
            }
        } else {
            *b_q28 = SILK_TRANSITION_LP_B_Q28[ind];
            *a_q28 = SILK_TRANSITION_LP_A_Q28[ind];
        }
    } else {
        *b_q28 = SILK_TRANSITION_LP_B_Q28[4];
        *a_q28 = SILK_TRANSITION_LP_A_Q28[4];
    };
}

///
/// Low-pass filter with variable cutoff frequency based on
/// piece-wise linear interpolation between elliptic filters
///
/// Start by setting ps_enc_c->mode <> 0;
/// Deactivate by setting ps_enc_c->mode = 0;
///
/// ```text
/// ps_lp         _i/O  LP filter state
/// frame        _i/O  Low-pass filtered output signal
/// frame_length _i    Frame length
/// ```
/// Upstream C: silk/LP_variable_cutoff.c:silk_LP_variable_cutoff
pub(crate) fn silk_lp_variable_cutoff(ps_lp: &mut silk_LP_state, frame: &mut [i16]) {
    assert!(
        ps_lp.transition_frame_no >= 0 && ps_lp.transition_frame_no <= TRANSITION_FRAMES as i32
    );

    /* Run filter if needed */
    if ps_lp.mode != 0 {
        /* Calculate index and interpolation factor for interpolation */
        let fac_q16 = (TRANSITION_FRAMES as i32 - ps_lp.transition_frame_no) << (16 - 6);
        let ind = fac_q16 >> 16;
        let fac_q16 = fac_q16 - (ind << 16);

        let mut b_q28: [i32; TRANSITION_NB] = [0; TRANSITION_NB];
        let mut a_q28: [i32; TRANSITION_NA] = [0; TRANSITION_NA];

        silk_lp_interpolate_filter_taps(&mut b_q28, &mut a_q28, ind as usize, fac_q16);
        ps_lp.transition_frame_no =
            (ps_lp.transition_frame_no + ps_lp.mode).clamp(0, 5120 / (5 * 4));
        silk_biquad_alt_stride1(&b_q28, &a_q28, &mut ps_lp.in_lp_state, frame);
    }
}

/// Upstream C: silk/HP_variable_cutoff.c:silk_HP_variable_cutoff
pub(crate) fn silk_hp_variable_cutoff(state_fxx: &mut [silk_encoder_state_FLP]) {
    let quality_q15: i32;
    let pitch_freq_hz_q16: i32;
    let mut pitch_freq_log_q7: i32;
    let mut delta_freq_q7: i32;
    let ps_enc_c1: &mut silk_encoder_state = &mut state_fxx[0].s_cmn;
    if i32::from(ps_enc_c1.prev_signal_type) == TYPE_VOICED {
        pitch_freq_hz_q16 = (((ps_enc_c1.fs_k_hz * 1000) as u32) << 16) as i32 / ps_enc_c1.prev_lag;
        pitch_freq_log_q7 = silk_lin2log(pitch_freq_hz_q16) - ((16) << 7);
        quality_q15 = ps_enc_c1.input_quality_bands_q15[0_usize];
        pitch_freq_log_q7 = (i64::from(pitch_freq_log_q7)
            + ((i64::from(
                ((i64::from(((-quality_q15 as u32) << 2) as i32) * i64::from(quality_q15 as i16))
                    >> 16) as i32,
            ) * i64::from(
                (pitch_freq_log_q7
                    - (silk_lin2log(
                        (f64::from(VARIABLE_HP_MIN_CUTOFF_HZ * ((1) << 16)) + 0.5f64) as i32,
                    ) - ((16) << 7))) as i16,
            )) >> 16)) as i32;
        delta_freq_q7 = pitch_freq_log_q7 - (ps_enc_c1.variable_hp_smth1_q15 >> 8);
        if delta_freq_q7 < 0 {
            delta_freq_q7 *= 3;
        }
        delta_freq_q7 = if -((f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64)
            as i32)
            > (f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32
        {
            if delta_freq_q7
                > -((f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32)
            {
                -((f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32)
            } else if delta_freq_q7
                < (f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32
            {
                (f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32
            } else {
                delta_freq_q7
            }
        } else if delta_freq_q7
            > (f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32
        {
            (f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32
        } else if delta_freq_q7
            < -((f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32)
        {
            -((f64::from(VARIABLE_HP_MAX_DELTA_FREQ * ((1) << 7) as f32) + 0.5f64) as i32)
        } else {
            delta_freq_q7
        };
        ps_enc_c1.variable_hp_smth1_q15 = (i64::from(ps_enc_c1.variable_hp_smth1_q15)
            + ((i64::from(
                i32::from(ps_enc_c1.speech_activity_q8 as i16) * i32::from(delta_freq_q7 as i16),
            ) * i64::from(
                (f64::from(VARIABLE_HP_SMTH_COEF1 * ((1) << 16) as f32) + 0.5f64) as i32 as i16,
            )) >> 16)) as i32;
        ps_enc_c1.variable_hp_smth1_q15 = if ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8)
            as i32
            > ((silk_lin2log(VARIABLE_HP_MAX_CUTOFF_HZ) as u32) << 8) as i32
        {
            if ps_enc_c1.variable_hp_smth1_q15
                > ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32
            {
                ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32
            } else if ps_enc_c1.variable_hp_smth1_q15
                < ((silk_lin2log(VARIABLE_HP_MAX_CUTOFF_HZ) as u32) << 8) as i32
            {
                ((silk_lin2log(VARIABLE_HP_MAX_CUTOFF_HZ) as u32) << 8) as i32
            } else {
                ps_enc_c1.variable_hp_smth1_q15
            }
        } else if ps_enc_c1.variable_hp_smth1_q15
            > ((silk_lin2log(VARIABLE_HP_MAX_CUTOFF_HZ) as u32) << 8) as i32
        {
            ((silk_lin2log(VARIABLE_HP_MAX_CUTOFF_HZ) as u32) << 8) as i32
        } else if ps_enc_c1.variable_hp_smth1_q15
            < ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32
        {
            ((silk_lin2log(VARIABLE_HP_MIN_CUTOFF_HZ) as u32) << 8) as i32
        } else {
            ps_enc_c1.variable_hp_smth1_q15
        };
    }
}

///
/// Second Order ARMA filter, alternative implementation
///
/// Slower than biquad() but uses more precise coefficients.
/// Can handle (slowly) varying coefficients.
///
/// ```text
/// b_q28  _i     MA coefficients [3]
/// a_q28  _i     AR coefficients [2]
/// s      _i/O   State vector [2]
/// in     _i/O   input/output signal, length must be even
/// ```
/// Upstream C: silk/biquad_alt.c:silk_biquad_alt_stride1
fn silk_biquad_alt_stride1(
    b_q28: &[i32; 3],
    a_q28: &[i32; 2],
    s: &mut [i32; 2],
    signal: &mut [i16],
) {
    /* DIRECT FORM II TRANSPOSED (uses 2 element state vector) */

    /* Negate a_q28 values and split in two parts */
    let a0_l_q28 = -a_q28[0] & 0x3fff;
    let a0_u_q28 = -a_q28[0] >> 14;
    let a1_l_q28 = -a_q28[1] & 0x3fff;
    let a1_u_q28 = -a_q28[1] >> 14;

    assert_eq!(signal.len() % 2, 0);

    for signal in signal.iter_mut() {
        let inval = i32::from(*signal);

        /* s[ 0 ], s[ 1 ]: Q12 */
        let out32_q14 = silk_smlawb(s[0], b_q28[0], inval) << 2;

        s[0] = s[1] + silk_rshift_round(silk_smulwb(out32_q14, a0_l_q28), 14);
        s[0] = silk_smlawb(s[0], out32_q14, a0_u_q28);
        s[0] = silk_smlawb(s[0], b_q28[1], inval);

        s[1] = silk_rshift_round(silk_smulwb(out32_q14, a1_l_q28), 14);
        s[1] = silk_smlawb(s[1], out32_q14, a1_u_q28);
        s[1] = silk_smlawb(s[1], b_q28[2], inval);

        /* Scale back to Q0 and saturate */
        *signal = silk_sat16((out32_q14 + (1 << 14) - 1) >> 14) as i16;
    }
}
