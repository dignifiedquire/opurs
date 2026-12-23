//! Log to linear scale conversion.
//!
//! Upstream C: `silk/log2lin.c`

use crate::silk::typedefs::SILK_INT32_MAX;

///
/// Approximation of 2^() (very close inverse of silk_lin2log()) */
/// Convert input to a linear scale
/// Upstream C: silk/log2lin.c:silk_log2lin
#[must_use]
pub(crate) fn silk_log2lin(in_log_q7: i32) -> i32 {
    let mut out: i32;

    if in_log_q7 < 0 {
        return 0;
    } else if in_log_q7 >= 3967 {
        return SILK_INT32_MAX;
    }
    out = (1) << (in_log_q7 >> 7);
    let frac_q7: i32 = in_log_q7 & 0x7f;
    if in_log_q7 < 2048 {
        out = out
            + ((out
                * (i64::from(frac_q7)
                    + ((i64::from(i32::from(frac_q7 as i16) * i32::from((128 - frac_q7) as i16))
                        * i64::from(-174_i16))
                        >> 16)) as i32)
                >> 7);
    } else {
        out = out
            + (out >> 7)
                * (i64::from(frac_q7)
                    + ((i64::from(i32::from(frac_q7 as i16) * i32::from((128 - frac_q7) as i16))
                        * i64::from(-174_i16))
                        >> 16)) as i32;
    }
    out
}
