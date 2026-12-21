//! Safe SIMD entry points must reject short slices instead of reading or writing past them.
#![cfg(feature = "simd")]

use opurs::internals::{
    celt_inner_prod, celt_pitch_xcorr, comb_filter_const, dual_inner_prod, op_pvq_search,
    opus_select_arch, silk_lpc_inverse_pred_gain, xcorr_kernel,
};

#[test]
#[should_panic]
fn celt_inner_prod_rejects_short_input() {
    celt_inner_prod(&[1.0; 16], &[1.0; 8], 16, opus_select_arch());
}

#[test]
#[should_panic]
fn dual_inner_prod_rejects_short_input() {
    dual_inner_prod(&[1.0; 16], &[1.0; 16], &[1.0; 8], 16, opus_select_arch());
}

#[test]
#[should_panic]
fn xcorr_kernel_rejects_short_input() {
    let mut sum = [0.0; 4];
    xcorr_kernel(&[1.0; 16], &[1.0; 16], &mut sum, 16, opus_select_arch());
}

#[test]
#[should_panic]
fn celt_pitch_xcorr_rejects_short_input() {
    let mut xcorr = [0.0; 16];
    celt_pitch_xcorr(&[1.0; 64], &[1.0; 64], &mut xcorr, 64, opus_select_arch());
}

#[test]
#[should_panic]
fn op_pvq_search_rejects_short_pulses() {
    let mut x = [1.0; 8];
    let mut iy = [0; 4];
    op_pvq_search(&mut x, &mut iy, 4, 8, opus_select_arch());
}

#[test]
#[should_panic]
fn comb_filter_const_rejects_short_history() {
    let mut y = [0.0; 64];
    comb_filter_const(
        &mut y,
        0,
        &[1.0; 64],
        10,
        15,
        32,
        0.5,
        0.25,
        0.125,
        opus_select_arch(),
    );
}

#[test]
#[should_panic]
fn silk_lpc_inverse_pred_gain_rejects_more_than_24_coefficients() {
    silk_lpc_inverse_pred_gain(&[0; 32], opus_select_arch());
}
