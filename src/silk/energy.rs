//! Energies and inner products of `i16` vectors.
//!
//! Upstream C: `silk/sum_sqr_shift.c`
//! Upstream C: `silk/inner_prod_aligned.c`

use crate::silk::fixed_point::{silk_clz32, silk_smulbb};

/// Rust-specific helper: inner loop for silk_sum_sqr_shift
fn silk_sum_sqr_shift_inner(mut nrg: i32, shft: i32, x: &[i16]) -> i32 {
    let len = x.len();

    let mut _i = 0;
    while _i < len - 1 {
        let nrg_tmp = silk_smulbb(i32::from(x[_i]), i32::from(x[_i])) as u32;
        let nrg_tmp =
            nrg_tmp.wrapping_add(silk_smulbb(i32::from(x[_i + 1]), i32::from(x[_i + 1])) as u32);
        nrg = nrg.wrapping_add((nrg_tmp >> shft) as i32);
        _i += 2;
    }
    if _i < len {
        /* One sample left to process */
        let nrg_tmp = silk_smulbb(i32::from(x[_i]), i32::from(x[_i])) as u32;
        nrg = nrg.wrapping_add((nrg_tmp >> shft) as i32);
    }

    nrg
}

///
/// Compute number of bits to right shift the sum of squares of a vector of int16s to make it fit in an int32
///
/// ```text
/// energy   O   Energy of x, after shifting to the right
/// shift    O   Number of bits right shift applied to energy
/// x        I   Input vector
/// len      I   Length of input vector
/// ```
/// Upstream C: silk/sum_sqr_shift.c:silk_sum_sqr_shift
pub(crate) fn silk_sum_sqr_shift(energy: &mut i32, shift: &mut i32, x: &[i16]) {
    let len = x.len();

    /* Do a first run with the maximum shift we could have. */
    let shft = 31 - silk_clz32(len as i32);
    /* Let's be conservative with rounding and start with nrg=len. */
    let nrg = silk_sum_sqr_shift_inner(len as i32, shft, x);

    /* Make sure the result will fit in a 32-bit signed integer with two bits
    of headroom. */
    let shft = (shft + 3 - silk_clz32(nrg)).max(0);
    let nrg = silk_sum_sqr_shift_inner(0, shft, x);

    /* Output arguments */
    *shift = shft;
    *energy = nrg;
}

/// Upstream C: silk/inner_prod_aligned.c:silk_inner_prod_aligned_scale
#[must_use]
pub fn silk_inner_prod_aligned_scale(
    in_vec1: &[i16],
    in_vec2: &[i16],
    scale: i32,
    len: i32,
) -> i32 {
    let mut _i: i32;
    let mut sum: i32 = 0;
    _i = 0;
    while _i < len {
        sum += (i32::from(in_vec1[_i as usize]) * i32::from(in_vec2[_i as usize])) >> scale;
        _i += 1;
    }
    sum
}
