//! Floating-point residual energy computation.
//!
//! Upstream c: `silk/float/residual_energy_FLP.c`

use crate::silk::{
    define::MAX_NB_SUBFR,
    float::{energy_flp::silk_energy_flp, lpc_analysis_filter_flp::silk_lpc_analysis_filter_flp},
};

const MAX_ITERATIONS_RESIDUAL_NRG: usize = 10;
const REGULARIZATION_FACTOR: f32 = 1e-8;

/// Upstream c: silk/float/residual_energy_FLP.c:silk_residual_energy_covar_FLP
#[cfg_attr(
    not(feature = "internals"),
    allow(dead_code, reason = "used through `internals`")
)]
pub fn silk_residual_energy_covar_flp(
    c: &[f32],
    w_xx_mat: &mut [f32],
    w_xx_vec: &[f32],
    wxx: f32,
    d: i32,
) -> f32 {
    debug_assert!(d >= 0);
    let d = d as usize;
    debug_assert!(c.len() >= d);
    debug_assert!(w_xx_vec.len() >= d);
    debug_assert!(w_xx_mat.len() >= d * d);

    let mut nrg = 0.0f32;
    let mut regularization = if d > 0 {
        REGULARIZATION_FACTOR * (w_xx_mat[0] + w_xx_mat[d * d - 1])
    } else {
        0.0
    };
    let mut k = 0usize;
    while k < MAX_ITERATIONS_RESIDUAL_NRG {
        nrg = wxx;

        let mut tmp = 0.0f32;
        for _i in 0..d {
            tmp += w_xx_vec[_i] * c[_i];
        }
        nrg -= 2.0 * tmp;

        for _i in 0..d {
            tmp = 0.0;
            for j in (_i + 1)..d {
                tmp += w_xx_mat[_i * d + j] * c[j];
            }
            nrg += c[_i] * (2.0 * tmp + w_xx_mat[_i * d + _i] * c[_i]);
        }

        if nrg > 0.0 {
            break;
        }

        for _i in 0..d {
            w_xx_mat[_i * d + _i] += regularization;
        }
        regularization *= 2.0;
        k += 1;
    }

    if k == MAX_ITERATIONS_RESIDUAL_NRG {
        #[cfg(feature = "assertions")]
        assert!(nrg == 0.0);
        nrg = 1.0;
    }

    nrg
}

/// Upstream c: silk/float/residual_energy_FLP.c:silk_residual_energy_FLP
pub(crate) fn silk_residual_energy_flp(
    nrgs: &mut [f32],
    x: &[f32],
    a: &[[f32; 16]],
    gains: &[f32],
    subfr_length: i32,
    nb_subfr: i32,
    lpc_order: i32,
) {
    let mut lpc_res: [f32; 192] = [0.; 192];
    let res_off = lpc_order as usize;
    let shift: i32 = lpc_order + subfr_length;
    silk_lpc_analysis_filter_flp(
        &mut lpc_res,
        &a[0],
        &x[0..(2 * shift) as usize],
        2 * shift,
        lpc_order,
    );
    nrgs[0] = ((gains[0] * gains[0]) as f64
        * silk_energy_flp(&lpc_res[res_off..res_off + subfr_length as usize])) as f32;
    nrgs[1] = ((gains[1] * gains[1]) as f64
        * silk_energy_flp(
            &lpc_res[res_off + shift as usize..res_off + shift as usize + subfr_length as usize],
        )) as f32;
    if nb_subfr == MAX_NB_SUBFR as i32 {
        silk_lpc_analysis_filter_flp(
            &mut lpc_res,
            &a[1],
            &x[(2 * shift) as usize..(4 * shift) as usize],
            2 * shift,
            lpc_order,
        );
        nrgs[2] = ((gains[2] * gains[2]) as f64
            * silk_energy_flp(&lpc_res[res_off..res_off + subfr_length as usize]))
            as f32;
        nrgs[3] = ((gains[3] * gains[3]) as f64
            * silk_energy_flp(
                &lpc_res
                    [res_off + shift as usize..res_off + shift as usize + subfr_length as usize],
            )) as f32;
    }
}
