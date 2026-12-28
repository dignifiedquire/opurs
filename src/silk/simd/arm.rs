//! Scalar functions compiled for NEON, because NEON comes with 32 registers for `f64`.
// With the 16 of Rust's targets, encoding voice takes 3 to 5 percent more cycles on a Neoverse N2.

use crate::{
    arch::Arch,
    silk::float::{lpc::burg_modified_scalar, math::inner_product_scalar},
};

// Upstream C: silk/float/inner_product_FLP.c:silk_inner_product_FLP_c
#[target_feature(enable = "neon,v7")]
#[must_use]
pub(super) fn inner_product_neon(data1: &[f32], data2: &[f32]) -> f64 {
    inner_product_scalar(data1, data2)
}

// Upstream C: silk/float/burg_modified_FLP.c:silk_burg_modified_FLP
#[target_feature(enable = "neon,v7")]
pub(super) fn burg_modified_neon(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
    arch: Arch,
) -> f32 {
    burg_modified_scalar(a, x, min_inv_gain, subfr_length, nb_subfr, d, arch)
}
