//! Energies and inner products of `i16` vectors.
//!
//! Upstream C: `silk/sum_sqr_shift.c`
//! Upstream C: `silk/inner_prod_aligned.c`

use crate::silk::fixed_point::{clz32, smulbb};

/// Rust-specific helper: inner loop for sum_sqr_shift
fn sum_sqr_shift_inner(mut nrg: i32, shft: i32, x: &[i16]) -> i32 {
    let len = x.len();

    let mut _i = 0;
    while _i < len - 1 {
        let nrg_tmp = smulbb(i32::from(x[_i]), i32::from(x[_i])) as u32;
        let nrg_tmp =
            nrg_tmp.wrapping_add(smulbb(i32::from(x[_i + 1]), i32::from(x[_i + 1])) as u32);
        nrg = nrg.wrapping_add((nrg_tmp >> shft) as i32);
        _i += 2;
    }
    if _i < len {
        /* One sample left to process */
        let nrg_tmp = smulbb(i32::from(x[_i]), i32::from(x[_i])) as u32;
        nrg = nrg.wrapping_add((nrg_tmp >> shft) as i32);
    }

    nrg
}

/// Energy of a signal, shifted right to fit in 32 bits.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ShiftedEnergy {
    pub energy: i32,
    pub shift: i32,
}

/// Returns the energy of `x` with two bits of headroom.
///
/// Upstream C: silk/sum_sqr_shift.c:silk_sum_sqr_shift
#[must_use]
pub(crate) fn sum_sqr_shift(x: &[i16]) -> ShiftedEnergy {
    let len = x.len();

    /* Do a first run with the maximum shift we could have. */
    let shft = 31 - clz32(len as i32);
    /* Let's be conservative with rounding and start with nrg=len. */
    let nrg = sum_sqr_shift_inner(len as i32, shft, x);

    /* Make sure the result will fit in a 32-bit signed integer with two bits
    of headroom. */
    let shift = (shft + 3 - clz32(nrg)).max(0);
    let energy = sum_sqr_shift_inner(0, shift, x);

    ShiftedEnergy { energy, shift }
}

/// Upstream C: silk/inner_prod_aligned.c:silk_inner_prod_aligned_scale
#[must_use]
pub fn inner_prod_aligned_scale(in_vec1: &[i16], in_vec2: &[i16], scale: i32, len: i32) -> i32 {
    let mut _i: i32;
    let mut sum: i32 = 0;
    _i = 0;
    while _i < len {
        sum += (i32::from(in_vec1[_i as usize]) * i32::from(in_vec2[_i as usize])) >> scale;
        _i += 1;
    }
    sum
}
