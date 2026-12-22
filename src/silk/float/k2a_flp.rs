//! Floating-point reflection coefficients to LPC conversion.
//!
//! Upstream c: `silk/float/k2a_FLP.c`

/// Upstream c: silk/float/k2a_FLP.c:silk_k2a_FLP
pub(crate) fn silk_k2a_flp(a: &mut [f32], rc: &[f32], order: i32) {
    for (k, &rck) in rc[..order as usize].iter().enumerate() {
        let (first, last) = a[..k].split_at_mut(k / 2);
        for (first, last) in first.iter_mut().zip(last.iter_mut().rev()) {
            let (tmp1, tmp2) = (*first, *last);
            *first = tmp1 + tmp2 * rck;
            *last = tmp2 + tmp1 * rck;
        }
        if k % 2 == 1 {
            last[0] += last[0] * rck;
        }
        a[k] = -rck;
    }
}
