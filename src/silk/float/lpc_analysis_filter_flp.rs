//! Floating-point LPC analysis filter.
//!
//! Upstream C: `silk/float/LPC_analysis_filter_FLP.c`

/// Predicts `N` consecutive samples from the ones before them.
///
/// `history` starts `ORDER` samples before the first predicted one. The products of each
/// prediction are added in the order of the coefficients.
#[inline]
fn predict<const ORDER: usize, const N: usize>(
    history: &[f32],
    pred_coef: &[f32; ORDER],
) -> [f32; N] {
    let mut prediction = [0.0; N];
    for (delay, &coef) in pred_coef.iter().enumerate() {
        let delayed = &history[ORDER - 1 - delay..][..N];
        for (prediction, &sample) in prediction.iter_mut().zip(delayed) {
            let product = sample * coef;
            *prediction = if delay == 0 {
                product
            } else {
                *prediction + product
            };
        }
    }
    prediction
}

/// Filters `BLOCK` samples at a time.
#[inline]
fn filter<const ORDER: usize, const BLOCK: usize>(r_lpc: &mut [f32], pred_coef: &[f32], s: &[f32]) {
    let mut coefs = [0.0; ORDER];
    coefs.copy_from_slice(&pred_coef[..ORDER]);
    let (blocks, rest) = r_lpc[ORDER..].as_chunks_mut::<BLOCK>();
    let rest_start = blocks.len() * BLOCK;
    for (r_lpc, s) in blocks
        .iter_mut()
        .zip(s.windows(ORDER + BLOCK).step_by(BLOCK))
    {
        let prediction = predict::<ORDER, BLOCK>(s, &coefs);
        for ((r_lpc, &sample), prediction) in r_lpc.iter_mut().zip(&s[ORDER..]).zip(prediction) {
            *r_lpc = sample - prediction;
        }
    }
    for (r_lpc, s) in rest.iter_mut().zip(s[rest_start..].windows(ORDER + 1)) {
        let [prediction] = predict::<ORDER, 1>(s, &coefs);
        *r_lpc = s[ORDER] - prediction;
    }
}

/// Upstream C: silk/float/LPC_analysis_filter_FLP.c:silk_LPC_analysis_filter_FLP
pub(crate) fn silk_lpc_analysis_filter_flp(
    r_lpc: &mut [f32],
    pred_coef: &[f32],
    s: &[f32],
    length: i32,
    order: i32,
) {
    debug_assert!(order <= length);
    let r_lpc = &mut r_lpc[..length as usize];
    let s = &s[..length as usize];
    match order {
        6 => filter::<6, 8>(r_lpc, pred_coef, s),
        8 => filter::<8, 8>(r_lpc, pred_coef, s),
        10 => filter::<10, 8>(r_lpc, pred_coef, s),
        12 => filter::<12, 8>(r_lpc, pred_coef, s),
        16 => filter::<16, 16>(r_lpc, pred_coef, s),
        _ => debug_assert!(false, "libopus: assert(0) called"),
    }
    r_lpc[..order as usize].fill(0.0);
}
