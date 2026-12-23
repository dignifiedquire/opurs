//! Floating-point Schur algorithm.
//!
//! Upstream C: `silk/float/schur_FLP.c`

/// Upstream C: silk/float/schur_FLP.c:silk_schur_FLP
pub(crate) fn silk_schur_flp(refl_coef: &mut [f32], auto_corr: &[f32], order: i32) -> f32 {
    debug_assert!((0..=24).contains(&order));
    let order = order as usize;
    // C keeps these in one array of pairs, but as two arrays they are vectors.
    let mut forward = [0.0f64; 25];
    for (forward, &auto_corr) in forward.iter_mut().zip(&auto_corr[..=order]) {
        *forward = f64::from(auto_corr);
    }
    let mut backward = forward;
    for (k, refl_coef) in refl_coef[..order].iter_mut().enumerate() {
        let rc = -forward[k + 1] / backward[0].max(f64::from(1e-9f32));
        *refl_coef = rc as f32;
        for (forward, backward) in forward[k + 1..=order].iter_mut().zip(&mut backward) {
            let (ctmp1, ctmp2) = (*forward, *backward);
            *forward = ctmp1 + ctmp2 * rc;
            *backward = ctmp2 + ctmp1 * rc;
        }
    }
    backward[0] as f32
}
