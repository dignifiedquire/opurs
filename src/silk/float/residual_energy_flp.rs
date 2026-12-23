//! Floating-point residual energy computation.
//!
//! Upstream c: `silk/float/residual_energy_FLP.c`

use crate::silk::{
    define::MAX_NB_SUBFR,
    float::{energy_flp::silk_energy_flp, lpc_analysis_filter_flp::silk_lpc_analysis_filter_flp},
};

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
    nrgs[0] = (f64::from(gains[0] * gains[0])
        * silk_energy_flp(&lpc_res[res_off..res_off + subfr_length as usize])) as f32;
    nrgs[1] = (f64::from(gains[1] * gains[1])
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
        nrgs[2] = (f64::from(gains[2] * gains[2])
            * silk_energy_flp(&lpc_res[res_off..res_off + subfr_length as usize]))
            as f32;
        nrgs[3] = (f64::from(gains[3] * gains[3])
            * silk_energy_flp(
                &lpc_res
                    [res_off + shift as usize..res_off + shift as usize + subfr_length as usize],
            )) as f32;
    }
}
