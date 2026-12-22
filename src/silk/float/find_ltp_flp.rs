//! Floating-point LTP coefficient search.
//!
//! Upstream c: `silk/float/find_LTP_FLP.c`

use crate::{
    arch::Arch,
    silk::{
        define,
        float::{
            corr_matrix_flp::{silk_corr_matrix_flp, silk_corr_vector_flp},
            energy_flp::silk_energy_flp,
        },
        tuning_parameters::LTP_CORR_INV_MAX,
    },
};

const LTP_ORDER: usize = define::LTP_ORDER;

///
/// LTP analysis
///
/// ```text
/// xx[ MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER ]  /* O    Weight for LTP quantization
/// x_x[ MAX_NB_SUBFR * LTP_ORDER ]              /* O    Weight for LTP quantization
/// r_ptr[]                                     /* I    LPC residual
/// lag[ MAX_NB_SUBFR ]                         /* I    LTP lags
/// subfr_length                                /* I    Subframe length
/// nb_subfr                                    /* I    number of subframes
/// ```
/// Upstream c: silk/float/find_LTP_FLP.c:silk_find_ltp_flp
pub(crate) fn silk_find_ltp_flp(
    xx: &mut [f32],
    x_x: &mut [f32],
    r: &[f32],
    mut r_ptr: usize,
    lag: &[i32],
    subfr_length: usize,
    arch: Arch,
) {
    let nb_subfr = lag.len();
    let xx = &mut xx[..nb_subfr * LTP_ORDER * LTP_ORDER];
    let x_x = &mut x_x[..nb_subfr * LTP_ORDER];

    for ((xx_ptr, x_x_ptr), &lag) in xx
        .chunks_exact_mut(LTP_ORDER * LTP_ORDER)
        .zip(x_x.chunks_exact_mut(LTP_ORDER))
        .zip(lag)
    {
        let r_frame = &r[r_ptr..][..subfr_length];
        let lag_frame = &r[r_ptr - lag as usize - LTP_ORDER / 2..][..subfr_length + LTP_ORDER - 1];

        silk_corr_matrix_flp(lag_frame, subfr_length, xx_ptr, LTP_ORDER, arch);
        silk_corr_vector_flp(lag_frame, r_frame, x_x_ptr, arch);

        let xx = silk_energy_flp(&r[r_ptr..][..subfr_length + LTP_ORDER]) as f32;
        let temp = 1.0
            / xx.max(
                LTP_CORR_INV_MAX * 0.5 * (xx_ptr[0] + xx_ptr[LTP_ORDER * LTP_ORDER - 1]) + 1.0,
            );
        xx_ptr.iter_mut().for_each(|v| *v *= temp);
        x_x_ptr.iter_mut().for_each(|v| *v *= temp);

        r_ptr += subfr_length;
    }
}
