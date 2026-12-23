//! Stereo predictor decoding.
//!
//! Upstream C: `silk/stereo_decode_pred.c`

use crate::{
    celt::entdec::{EcDec, ec_dec_icdf},
    silk::{
        define::STEREO_QUANT_SUB_STEPS,
        macros::silk_smulwb,
        sigproc_fix::SILK_FIX_CONST,
        tables_other::{
            SILK_STEREO_ONLY_CODE_MID_ICDF, SILK_STEREO_PRED_JOINT_ICDF,
            SILK_STEREO_PRED_QUANT_Q13, SILK_UNIFORM3_ICDF, SILK_UNIFORM5_ICDF,
        },
    },
};

/// Decode mid/side predictors
///
/// ```text
/// ps_range_dec    I/O   Compressor data structure
/// pred_q13[]    O     Predictors
/// ```
pub(crate) fn silk_stereo_decode_pred(ps_range_dec: &mut EcDec<'_>, pred_q13: &mut [i32; 2]) {
    let n = ec_dec_icdf(ps_range_dec, &SILK_STEREO_PRED_JOINT_ICDF, 8) as usize;

    let mut ix: [[usize; 3]; 2] = [[0; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];

    /* Entropy decoding */
    let mut n = 0;
    while n < 2 {
        ix[n][0] = ec_dec_icdf(ps_range_dec, &SILK_UNIFORM3_ICDF, 8) as usize;
        ix[n][1] = ec_dec_icdf(ps_range_dec, &SILK_UNIFORM5_ICDF, 8) as usize;
        n += 1;
    }

    /* Dequantize */
    let mut n = 0;
    while n < 2 {
        ix[n][0] += 3 * ix[n][2];
        let low_q13 = i32::from(SILK_STEREO_PRED_QUANT_Q13[ix[n][0]]);
        let step_q13 = silk_smulwb(
            i32::from(SILK_STEREO_PRED_QUANT_Q13[ix[n][0] + 1]) - low_q13,
            SILK_FIX_CONST!(0.5 / f64::from(STEREO_QUANT_SUB_STEPS), 16),
        );

        pred_q13[n] = low_q13 + i32::from(step_q13 as i16) * i32::from((2 * ix[n][1] + 1) as i16);
        n += 1;
    }

    /* Subtract second from first predictor (helps when actually applying these) */
    pred_q13[0] -= pred_q13[1];
}

/// Decode mid-only flag
///
/// ```text
/// ps_range_dec        I/O   Compressor data structure
/// decode_only_mid   O     Flag that only mid channel has been coded
/// ```
pub(crate) fn silk_stereo_decode_mid_only(
    ps_range_dec: &mut EcDec<'_>,
    decode_only_mid: &mut bool,
) {
    /* Decode flag that only mid channel is coded */
    *decode_only_mid = ec_dec_icdf(ps_range_dec, &SILK_STEREO_ONLY_CODE_MID_ICDF, 8) != 0;
}
