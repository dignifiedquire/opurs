//! One-stage analysis filter bank.
//!
//! Upstream C: `silk/ana_filt_bank_1.c`

use crate::silk::{
    macros::{silk_smlawb, silk_smulwb},
    sigproc_fix::{silk_rshift_round, silk_sat16},
};

const A_FB1_20: i16 = ((5394) << 1) as i16;
const A_FB1_21: i16 = -24290_i16;
/// Upstream C: silk/ana_filt_bank_1.c:silk_ana_filt_bank_1
pub(crate) fn silk_ana_filt_bank_1(
    in_0: &[i16],
    s: &mut [i32],
    out_l: &mut [i16],
    out_h: &mut [i16],
    n: i32,
) {
    let n2 = (n >> 1) as usize;
    let (mut s0, mut s1) = (s[0], s[1]);
    for ((pair, out_l), out_h) in in_0
        .chunks_exact(2)
        .zip(&mut out_l[..n2])
        .zip(&mut out_h[..n2])
    {
        /* All-pass section for even input sample */
        let in32 = i32::from(pair[0]) << 10;
        let y = in32 - s0;
        let x = silk_smlawb(y, y, i32::from(A_FB1_21));
        let out_1 = s0 + x;
        s0 = in32 + x;

        /* All-pass section for odd input sample, and add to output of previous section */
        let in32 = i32::from(pair[1]) << 10;
        let y = in32 - s1;
        let x = silk_smulwb(y, i32::from(A_FB1_20));
        let out_2 = s1 + x;
        s1 = in32 + x;

        /* Add/subtract, convert back to int16 and store to output */
        *out_l = silk_sat16(silk_rshift_round(out_2 + out_1, 11)) as i16;
        *out_h = silk_sat16(silk_rshift_round(out_2 - out_1, 11)) as i16;
    }
    s[..2].copy_from_slice(&[s0, s1]);
}
