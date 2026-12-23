//! nlsf vector quantization.
//!
//! Upstream C: `silk/NLSF_VQ.c`

use crate::silk::define::MAX_LPC_ORDER;

///
/// Compute quantization errors for an lpc_order element input vector for a VQ codebook
/// Upstream C: silk/NLSF_VQ.c:silk_NLSF_VQ
pub(crate) fn silk_nlsf_vq(
    // Quantization errors [k]
    err_q24: &mut [i32],
    // Input vectors to be quantized [lpc_order]
    in_q15: &[i16],
    // Codebook vectors [k*lpc_order]
    p_cb_q8: &[u8],
    // Codebook weights [k*lpc_order]
    p_wght_q9: &[i16],
    // Number of codebook vectors
    k: usize,
    // Number of LPCs
    lpc_order: usize,
) {
    assert_eq!(err_q24.len(), k);
    assert_eq!(in_q15.len(), lpc_order);
    assert_eq!(p_cb_q8.len(), k * lpc_order);
    assert_eq!(p_wght_q9.len(), k * lpc_order);

    assert_eq!(lpc_order & 1, 0);

    debug_assert!(lpc_order <= MAX_LPC_ORDER);
    let codebook = p_cb_q8
        .chunks_exact(lpc_order)
        .zip(p_wght_q9.chunks_exact(lpc_order));
    for (err, (cb_q8, w_q9)) in err_q24.iter_mut().zip(codebook) {
        // Each coefficient is predicted from the one above it, and the last one from zero.
        let mut diffw_q24 = [0i32; MAX_LPC_ORDER + 1];
        for (((diffw_q24, &in_q15), &cb_q8), &w_q9) in
            diffw_q24.iter_mut().zip(in_q15).zip(cb_q8).zip(w_q9)
        {
            let diff_q15 = i32::from(in_q15) - (i32::from(cb_q8) << 7);
            *diffw_q24 = i32::from(diff_q15 as i16) * i32::from(w_q9);
        }
        *err = diffw_q24[..=lpc_order]
            .windows(2)
            .map(|pair| (pair[0] - (pair[1] >> 1)).abs())
            .sum();
    }
}
