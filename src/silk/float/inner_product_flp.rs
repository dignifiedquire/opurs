//! Floating-point inner product.
//!
//! Upstream c: `silk/float/inner_product_FLP.c`

///
/// Inner product of two silk_float arrays, with result as double.
/// When the `simd` feature is enabled, dispatches to AVX2/NEON on supported platforms.
/// Upstream c: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[cfg(feature = "simd")]
pub fn silk_inner_product_flp(data1: &[f32], data2: &[f32], arch: crate::arch::Arch) -> f64 {
    crate::silk::simd::silk_inner_product_flp(data1, data2, arch)
}

///
/// Inner product of two silk_float arrays, with result as double (scalar-only build).
/// Upstream c: silk/float/SigProc_FLP.h:silk_inner_product_FLP
#[cfg(not(feature = "simd"))]
pub fn silk_inner_product_flp(data1: &[f32], data2: &[f32], _arch: crate::arch::Arch) -> f64 {
    silk_inner_product_flp_scalar(data1, data2)
}

/// Scalar implementation of f32→f64 inner product.
pub fn silk_inner_product_flp_scalar(data1: &[f32], data2: &[f32]) -> f64 {
    data1
        .iter()
        .zip(data2.iter())
        .map(|(&x1, &x2)| x1 as f64 * x2 as f64)
        .sum()
}

/// Returns the inner product of two equal-length slices as `f64`.
pub fn silk_inner_product2_flp(lhs: &[f32], rhs: &[f32]) -> f64 {
    assert_eq!(lhs.len(), rhs.len());

    // Eight accumulators, paired as below, fix the summation order the encoder output depends on.
    let (lhs_blocks, lhs_tail) = lhs.as_chunks::<8>();
    let (rhs_blocks, rhs_tail) = rhs.as_chunks::<8>();
    let mut acc = [0.0f64; 8];
    for (l, r) in lhs_blocks.iter().zip(rhs_blocks) {
        for i in 0..8 {
            acc[i] += l[i] as f64 * r[i] as f64;
        }
    }

    let mut res = 0.0;
    res += acc[0] + acc[4];
    res += acc[1] + acc[5];
    res += acc[2] + acc[6];
    res += acc[3] + acc[7];
    for (&l, &r) in lhs_tail.iter().zip(rhs_tail) {
        res += l as f64 * r as f64;
    }
    res
}
