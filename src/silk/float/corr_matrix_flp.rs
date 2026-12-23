//! Floating-point correlation matrix computation.
//!
//! Upstream c: `silk/float/corrMatrix_FLP.c`

use crate::{
    arch::Arch,
    silk::float::{energy_flp::silk_energy_flp, inner_product_flp::silk_inner_product_flp},
};

// Correlation matrix computations for LS estimate.

///
/// Calculates correlation vector x'*t
///
/// ```text
/// x       _i    x vector [L+Order-1] used to create x
/// t       _i    Target vector [L]
/// L       _i    Length of vectors
/// Order   _i    Max lag for correlation
/// xt      O    x'*t correlation vector [Order]
/// ```
/// Upstream c: silk/float/corrMatrix_FLP.c:silk_corr_vector_flp
pub fn silk_corr_vector_flp(x: &[f32], t: &[f32], xt: &mut [f32], arch: Arch) {
    let len = t.len();
    let order = xt.len();
    assert_eq!(x.len(), len + order - 1);

    for (lag, xt) in xt.iter_mut().enumerate() {
        *xt = silk_inner_product_flp(&x[order - 1 - lag..][..len], t, arch) as f32;
    }
}

///
/// Calculates correlation matrix x'*x
///
/// ```text
/// x       _i   x vector [ L+Order-1 ] used to create x
/// L       _i   Length of vectors
/// Order   _i   Max lag for correlation
/// xx      O   x'*x correlation matrix [Order x Order]
/// ```
/// Upstream c: silk/float/corrMatrix_FLP.c:silk_corr_matrix_flp
pub fn silk_corr_matrix_flp(x: &[f32], len: usize, xx: &mut [f32], order: usize, arch: Arch) {
    assert_eq!(x.len(), len + order - 1);
    assert_eq!(xx.len(), order * order);

    let window_at = |lag: usize| &x[order - 1 - lag..][..len];
    let hvalue_at = |lag: usize| x[order - 1 - lag];
    let tvalue_at = |lag: usize| x[order + len - 1 - lag];

    // calculate the diagonal by using a sliding window
    for lag in 0..order {
        // use a sliding window
        let mut energy = if lag == 0 {
            silk_energy_flp(window_at(0))
        } else {
            silk_inner_product_flp(window_at(0), window_at(lag), arch)
        };
        xx[lag * order] = energy as f32;
        xx[lag] = energy as f32;

        for j in 1..(order - lag) {
            energy +=
                // yes, this is how it's done in the c impl: the sliding window diff is calculated as an f32
                f64::from(hvalue_at(j) * hvalue_at(lag + j) - tvalue_at(j) * tvalue_at(lag + j));
            xx[(lag + j) * order + j] = energy as f32;
            xx[j * order + lag + j] = energy as f32;
        }
    }
}
