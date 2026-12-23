//! Stereo predictor encoding.
//!
//! Upstream c: `silk/stereo_encode_pred.c`

use crate::{
    celt::entenc::{EcEnc, ec_enc_icdf},
    silk::tables_other::{
        SILK_STEREO_ONLY_CODE_MID_ICDF, SILK_STEREO_PRED_JOINT_ICDF, SILK_UNIFORM3_ICDF,
        SILK_UNIFORM5_ICDF,
    },
};

/// Upstream c: silk/stereo_encode_pred.c:silk_stereo_encode_pred
pub(crate) fn silk_stereo_encode_pred(ps_range_enc: &mut EcEnc<'_>, ix: &[[i8; 3]]) {
    let mut n: i32;
    n = 5 * i32::from(ix[0][2_usize]) + i32::from(ix[1][2_usize]);
    debug_assert!(n < 25);
    ec_enc_icdf(ps_range_enc, n, &SILK_STEREO_PRED_JOINT_ICDF, 8);
    n = 0;
    while n < 2 {
        debug_assert!(i32::from(ix[n as usize][0_usize]) < 3);
        debug_assert!(i32::from(ix[n as usize][1_usize]) < 5);
        ec_enc_icdf(
            ps_range_enc,
            i32::from(ix[n as usize][0_usize]),
            &SILK_UNIFORM3_ICDF,
            8,
        );
        ec_enc_icdf(
            ps_range_enc,
            i32::from(ix[n as usize][1_usize]),
            &SILK_UNIFORM5_ICDF,
            8,
        );
        n += 1;
    }
}
/// Upstream c: silk/stereo_encode_pred.c:silk_stereo_encode_mid_only
pub(crate) fn silk_stereo_encode_mid_only(ps_range_enc: &mut EcEnc<'_>, mid_only_flag: i8) {
    ec_enc_icdf(
        ps_range_enc,
        i32::from(mid_only_flag),
        &SILK_STEREO_ONLY_CODE_MID_ICDF,
        8,
    );
}
