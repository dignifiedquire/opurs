//! Safe SIMD entry points must reject short slices instead of reading or writing past them.
#![cfg(feature = "simd")]

use opurs::internals::{
    celt_inner_prod, celt_pitch_xcorr, comb_filter_const, dual_inner_prod, op_pvq_search,
    opus_select_arch, silk_lpc_inverse_pred_gain, xcorr_kernel,
};

#[test]
#[should_panic]
fn celt_inner_prod_rejects_short_input() {
    let _ = celt_inner_prod(&[1.0; 16], &[1.0; 8], 16, opus_select_arch());
}

#[test]
#[should_panic]
fn dual_inner_prod_rejects_short_input() {
    let _ = dual_inner_prod(&[1.0; 16], &[1.0; 16], &[1.0; 8], 16, opus_select_arch());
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
    let _ = silk_lpc_inverse_pred_gain(&[0; 32], opus_select_arch());
}

#[cfg(feature = "deep-plc")]
mod dnn {
    use opurs::internals::{
        SparseIndex, cgemv8x4, opus_select_arch, sgemv, sparse_cgemv8x4, sparse_sgemv8x4,
    };

    #[test]
    #[should_panic]
    fn sgemv_rejects_short_weights() {
        let mut out = [0.0; 16];
        sgemv(
            &mut out,
            &[1.0; 128],
            16,
            16,
            16,
            &[1.0; 16],
            opus_select_arch(),
        );
    }

    #[test]
    #[should_panic]
    fn cgemv8x4_rejects_more_columns_than_the_quantizer_holds() {
        let cols = 2032;
        let mut out = [0.0; 8];
        let w = vec![1i8; 8 * cols];
        let x = vec![0.5; cols];
        cgemv8x4(&mut out, &w, &[1.0; 8], 8, cols, &x, opus_select_arch());
    }

    #[test]
    #[should_panic]
    fn sparse_sgemv8x4_rejects_short_weights() {
        let idx = SparseIndex::new(vec![2, 0, 4], 8, 8).expect("the index is valid");
        let mut out = [0.0; 8];
        sparse_sgemv8x4(&mut out, &[1.0; 32], &idx, &[1.0; 8], opus_select_arch());
    }

    #[test]
    #[should_panic]
    fn sparse_cgemv8x4_rejects_short_weights() {
        let idx = SparseIndex::new(vec![2, 0, 4], 8, 8).expect("the index is valid");
        let mut out = [0.0; 8];
        sparse_cgemv8x4(
            &mut out,
            &[1; 32],
            &idx,
            &[1.0; 8],
            &[0.5; 8],
            opus_select_arch(),
        );
    }

    #[test]
    fn sparse_index_rejects_positions_past_the_input() {
        assert!(SparseIndex::new(vec![1, 8], 8, 8).is_none());
        assert!(SparseIndex::new(vec![1, -4], 8, 8).is_none());
        assert!(SparseIndex::new(vec![1, 2], 8, 8).is_none());
        assert!(SparseIndex::new(vec![1, 4], 8, 8).is_some());
    }
}
