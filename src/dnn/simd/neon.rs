//! NEON SIMD implementations for DNN vector primitives on aarch64 and 32-bit ARM.
// Upstream C: `dnn/vec_neon.h`

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
// C fuses the multiply-adds on aarch64 only.
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{vcvtq_s32_f32 as to_i32, vfmaq_f32 as mul_add};
#[cfg(target_arch = "arm")]
use core::arch::arm::vmlaq_f32 as mul_add;
#[cfg(target_arch = "arm")]
use core::arch::arm::*;

use crate::dnn::kernels::MAX_INPUTS;
#[cfg(target_arch = "aarch64")]
use crate::float;

/// Rounds toward zero, as `vcvtq_s32_f32` does.
///
/// LLVM compiles that intrinsic to one scalar conversion per lane.
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn to_i32(x: float32x4_t) -> int32x4_t {
    vcvtq_n_s32_f32::<1>(vmulq_n_f32(x, 0.5))
}

/// Emulates `vcvtnq_s32_f32` for ARMv7 NEON.
///
/// Unlike the intrinsic of aarch64, it drops all but 8 fraction bits first and
/// rounds ties up.
// Upstream C: dnn/vec_neon.h:vcvtnq_s32_f32
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn vcvtnq_s32_f32(x: float32x4_t) -> int32x4_t {
    vrshrq_n_s32::<8>(vcvtq_n_s32_f32::<8>(x))
}

/// Stands in for the intrinsic of aarch64.
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn vpaddq_s16(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    vcombine_s16(
        vpadd_s16(vget_low_s16(a), vget_high_s16(a)),
        vpadd_s16(vget_low_s16(b), vget_high_s16(b)),
    )
}

/// Stands in for the intrinsic of aarch64.
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn vpaddq_s32(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    vcombine_s32(
        vpadd_s32(vget_low_s32(a), vget_high_s32(a)),
        vpadd_s32(vget_low_s32(b), vget_high_s32(b)),
    )
}

/// Stands in for the intrinsic of aarch64.
#[cfg(target_arch = "arm")]
#[inline]
#[target_feature(enable = "neon,v7")]
fn vmull_high_s8(a: int8x16_t, b: int8x16_t) -> int16x8_t {
    vmull_s8(vget_high_s8(a), vget_high_s8(b))
}

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[inline]
#[must_use]
pub(super) fn ld1q_f32(v: &[f32], i: usize) -> float32x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the load reads.
    unsafe { vld1q_f32(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[inline]
pub(super) fn st1q_f32(v: &mut [f32], i: usize, a: float32x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the store writes.
    unsafe { vst1q_f32(v.as_mut_ptr(), a) }
}

/// Loads the 16 bytes of `v[i..i + 16]`.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[inline]
#[must_use]
pub(super) fn ld1q_s8(v: &[i8], i: usize) -> int8x16_t {
    let v = &v[i..i + 16];
    // SAFETY: `v` holds the 16 bytes the load reads.
    unsafe { vld1q_s8(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 8]`.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[inline]
fn st1_s8(v: &mut [i8], i: usize, a: int8x8_t) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 bytes the store writes.
    unsafe { vst1_s8(v.as_mut_ptr(), a) }
}

/// Broadcasts the 4 bytes of `v[i..i + 4]` to every 32-bit lane.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[inline]
#[must_use]
pub(super) fn dup_s8x4(v: &[i8], i: usize) -> int8x16_t {
    let v = &v[i..i + 4];
    let word = i32::from_ne_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
    vreinterpretq_s8_s32(vdupq_n_s32(word))
}

// =========================================================================
// Activation helpers
// =========================================================================

/// Approximates e^x for 4 values, with NEON.
// Upstream C: dnn/vec_neon.h:exp4_approx
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
fn exp4_approx(x: float32x4_t) -> float32x4_t {
    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-88.0));

    // exp(x) = exp2(x/log(2)); add 127 for the exponent later
    let x = mul_add(vdupq_n_f32(127.0), x, vdupq_n_f32(1.44269504));

    // Split into integer and fractional parts
    let i = to_i32(x);
    let xf = vcvtq_f32_s32(i);
    let x = vsubq_f32(x, xf);

    let k0 = vdupq_n_f32(0.99992522);
    let k1 = vdupq_n_f32(0.69583354);
    let k2 = vdupq_n_f32(0.22606716);
    let k3 = vdupq_n_f32(0.078024523);
    let y = mul_add(k0, x, mul_add(k1, x, mul_add(k2, k3, x)));

    // Compute 2^i by shifting integer into exponent bits
    let exponent = vreinterpretq_f32_s32(vshlq_n_s32::<23>(i));
    vmulq_f32(y, exponent)
}

/// Approximates tanh() for 4 values, with NEON.
// Upstream C: dnn/vec_neon.h:tanh4_approx
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn tanh4_approx(x: float32x4_t) -> float32x4_t {
    let n0 = vdupq_n_f32(952.52801514);
    let n1 = vdupq_n_f32(96.39235687);
    let n2 = vdupq_n_f32(0.60863042);
    let d0 = vdupq_n_f32(952.72399902);
    let d1 = vdupq_n_f32(413.36801147);
    let d2 = vdupq_n_f32(11.88600922);
    let max_out = vdupq_n_f32(1.0);
    let min_out = vdupq_n_f32(-1.0);

    let x2 = vmulq_f32(x, x);
    let num = mul_add(n0, x2, mul_add(n1, n2, x2));
    let den = mul_add(d0, x2, mul_add(d1, d2, x2));
    let num = vmulq_f32(num, x);
    let den = vrecpeq_f32(den);
    let num = vmulq_f32(num, den);
    vmaxq_f32(min_out, vminq_f32(max_out, num))
}

/// Approximates the sigmoid function for 4 values, with NEON.
// Upstream C: dnn/vec_neon.h:sigmoid4_approx
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn sigmoid4_approx(x: float32x4_t) -> float32x4_t {
    let n0 = vdupq_n_f32(238.13200378);
    let n1 = vdupq_n_f32(6.02452230);
    let n2 = vdupq_n_f32(0.00950985);
    let d0 = vdupq_n_f32(952.72399902);
    let d1 = vdupq_n_f32(103.34200287);
    let d2 = vdupq_n_f32(0.74287558);
    let half = vdupq_n_f32(0.5);
    let max_out = vdupq_n_f32(1.0);
    let min_out = vdupq_n_f32(0.0);

    let x2 = vmulq_f32(x, x);
    let num = mul_add(n0, x2, mul_add(n1, n2, x2));
    let den = mul_add(d0, x2, mul_add(d1, d2, x2));
    let num = vmulq_f32(num, x);
    let den = vrecpeq_f32(den);
    let num = mul_add(half, num, den);
    vmaxq_f32(min_out, vminq_f32(max_out, num))
}

// =========================================================================
// Scalar wrappers via NEON (matching C vec_neon.h behavior)
// =========================================================================
// C's vec_neon.h redefines `lpcnet_exp`, `tanh_approx`, and `sigmoid_approx` to
// broadcast the scalar into a NEON register, call the 4-wide approximation (with
// vrecpe and, on aarch64, FMA), and extract lane 0. This gives different results
// than the scalar code due to FMA and approximate reciprocal.

/// Approximates e^x for a single value with [`exp4_approx`].
// Upstream C: dnn/vec_neon.h:lpcnet_exp
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
#[must_use]
pub(super) fn exp_approx_neon(x: f32) -> f32 {
    let xv = vdupq_n_f32(x);
    let yv = exp4_approx(xv);
    vgetq_lane_f32(yv, 0)
}

// =========================================================================
// Batch activation functions
// =========================================================================

/// Approximates tanh() for a slice, with NEON.
// Upstream C: dnn/vec_neon.h:vec_tanh
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn vec_tanh_neon(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        st1q_f32(chunk, 0, tanh4_approx(ld1q_f32(chunk, 0)));
    }
    // Scalar tail: C uses lpcnet_exp (NEON version) based formula
    for v in chunks.into_remainder() {
        let ex2 = exp_approx_neon(2.0 * *v);
        *v = (ex2 - 1.0) / (ex2 + 1.0);
    }
}

/// Approximates the sigmoid function for a slice, with NEON.
// Upstream C: dnn/vec_neon.h:vec_sigmoid
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn vec_sigmoid_neon(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        st1q_f32(chunk, 0, sigmoid4_approx(ld1q_f32(chunk, 0)));
    }
    // Scalar tail: C uses lpcnet_exp (NEON version) based formula
    for v in chunks.into_remainder() {
        let ex = exp_approx_neon(*v);
        *v = ex / (ex + 1.0);
    }
}

/// Computes the unnormalized softmax of a slice, exp() of each value, with NEON.
// Upstream C: dnn/vec_neon.h:softmax
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn softmax_neon(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        st1q_f32(chunk, 0, exp4_approx(ld1q_f32(chunk, 0)));
    }
    // Scalar tail: use `exp_approx_neon` for consistency
    for v in chunks.into_remainder() {
        *v = exp_approx_neon(*v);
    }
}

// =========================================================================
// Dense float GEMV
// =========================================================================

/// Multiplies a dense float matrix with a vector: `out = weights * x`, with NEON.
// Upstream C: dnn/vec_neon.h:sgemv
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn sgemv_neon(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    if rows & 0xf == 0 {
        sgemv16x1_neon(out, weights, rows, cols, col_stride, x);
    } else if rows & 0x7 == 0 {
        sgemv8x1_neon(out, weights, rows, cols, col_stride, x);
    } else {
        // Generic scalar fallback
        for i in 0..rows {
            out[i] = 0.0;
            for j in 0..cols {
                out[i] += weights[j * col_stride + i] * x[j];
            }
        }
    }
}

/// Computes [`sgemv_neon`] for a multiple of 16 rows.
// Upstream C: dnn/vec_neon.h:sgemv16x1
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn sgemv16x1_neon(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    let mut i = 0;
    while i < rows {
        let mut y0_3 = vdupq_n_f32(0.0);
        let mut y4_7 = vdupq_n_f32(0.0);
        let mut y8_11 = vdupq_n_f32(0.0);
        let mut y12_15 = vdupq_n_f32(0.0);

        for (c, &xj_scalar) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let w = &c[i..i + 16];
            let xj = vdupq_n_f32(xj_scalar);
            y0_3 = mul_add(y0_3, ld1q_f32(w, 0), xj);
            y4_7 = mul_add(y4_7, ld1q_f32(w, 4), xj);
            y8_11 = mul_add(y8_11, ld1q_f32(w, 8), xj);
            y12_15 = mul_add(y12_15, ld1q_f32(w, 12), xj);
        }

        st1q_f32(out, i, y0_3);
        st1q_f32(out, i + 4, y4_7);
        st1q_f32(out, i + 8, y8_11);
        st1q_f32(out, i + 12, y12_15);

        i += 16;
    }
}

/// Computes [`sgemv_neon`] for a multiple of 8 rows.
// Upstream C: dnn/vec_neon.h:sgemv8x1
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn sgemv8x1_neon(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    let mut i = 0;
    while i < rows {
        let mut y0_3 = vdupq_n_f32(0.0);
        let mut y4_7 = vdupq_n_f32(0.0);

        for (c, &xj_scalar) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let w = &c[i..i + 8];
            let xj = vdupq_n_f32(xj_scalar);
            y0_3 = mul_add(y0_3, ld1q_f32(w, 0), xj);
            y4_7 = mul_add(y4_7, ld1q_f32(w, 4), xj);
        }

        st1q_f32(out, i, y0_3);
        st1q_f32(out, i + 4, y4_7);

        i += 8;
    }
}

// =========================================================================
// Sparse float GEMV
// =========================================================================

/// Multiplies an 8x4 block-sparse float matrix with a vector, with NEON.
///
/// C has a scalar loop that rounds each product before adding it, so this
/// multiplies and adds separately instead of using fused operations. On 32-bit
/// ARM, NEON would replace subnormal numbers by zero, unlike the loop in C.
// Upstream C: dnn/vec_neon.h:sparse_sgemv8x4
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) fn sparse_sgemv8x4_neon(
    out: &mut [f32],
    w: &[f32],
    idx: &[i32],
    rows: usize,
    x: &[f32],
) {
    let (mut idx, mut w) = (idx, w);

    for out8 in out[..rows].chunks_exact_mut(8) {
        let Some((&cols, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(cols as usize);
        let (wg, wrest) = w.split_at(32 * cols as usize);
        (idx, w) = (rest, wrest);
        let mut y0_3 = vdupq_n_f32(0.0);
        let mut y4_7 = vdupq_n_f32(0.0);

        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let x4 = &x[pos as usize..][..4];

            let xj0 = vdupq_n_f32(x4[0]);
            y0_3 = vaddq_f32(y0_3, vmulq_f32(ld1q_f32(w32, 0), xj0));
            y4_7 = vaddq_f32(y4_7, vmulq_f32(ld1q_f32(w32, 4), xj0));

            let xj1 = vdupq_n_f32(x4[1]);
            y0_3 = vaddq_f32(y0_3, vmulq_f32(ld1q_f32(w32, 8), xj1));
            y4_7 = vaddq_f32(y4_7, vmulq_f32(ld1q_f32(w32, 12), xj1));

            let xj2 = vdupq_n_f32(x4[2]);
            y0_3 = vaddq_f32(y0_3, vmulq_f32(ld1q_f32(w32, 16), xj2));
            y4_7 = vaddq_f32(y4_7, vmulq_f32(ld1q_f32(w32, 20), xj2));

            let xj3 = vdupq_n_f32(x4[3]);
            y0_3 = vaddq_f32(y0_3, vmulq_f32(ld1q_f32(w32, 24), xj3));
            y4_7 = vaddq_f32(y4_7, vmulq_f32(ld1q_f32(w32, 28), xj3));
        }

        st1q_f32(out8, 0, y0_3);
        st1q_f32(out8, 4, y4_7);
    }
}

// =========================================================================
// Dense int8 GEMV
// =========================================================================

/// Adds the dot product of each 4 bytes of `a` and `b` to `acc`, without DOTPROD.
// Upstream C: dnn/vec_neon.h:vdotprod (non-DOTPROD path)
#[inline]
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn vdotprod_emulated(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    vpadalq_s16(
        acc,
        vpaddq_s16(
            vmull_s8(vget_low_s8(a), vget_low_s8(b)),
            vmull_high_s8(a, b),
        ),
    )
}

/// Returns whether an input is -128.
///
/// Only then can the 16-bit sum of two products overflow. C adds the products of neighboring
/// inputs, so [`add_products`] is exact for all other inputs.
#[inline]
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn has_minimum(x: &[i8]) -> bool {
    let (blocks, tail) = x.as_chunks::<16>();
    let mut found = vdupq_n_u8(0);
    for block in blocks {
        found = vorrq_u8(found, vceqq_s8(ld1q_s8(block, 0), vdupq_n_s8(i8::MIN)));
    }
    let found = vreinterpret_u64_u8(vorr_u8(vget_low_u8(found), vget_high_u8(found)));
    vget_lane_u64::<0>(found) != 0 || tail.contains(&i8::MIN)
}

/// Adds the products of two blocks of 4 inputs with 8 rows of weights to `sums`.
///
/// Each vector of `sums` holds two rows, with two sums for each. The sum of the
/// products of two inputs must fit into 16 bits, so one of the inputs must be
/// above -128.
#[inline]
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
fn add_products(sums: [int32x4_t; 4], w64: &[i8], x: [int8x16_t; 2]) -> [int32x4_t; 4] {
    let [x0, x1] = x.map(|x| vget_low_s8(x));
    let (a0, a1) = (ld1q_s8(w64, 0), ld1q_s8(w64, 16));
    let (b0, b1) = (ld1q_s8(w64, 32), ld1q_s8(w64, 48));
    let products0 = vmlal_s8(vmull_s8(vget_low_s8(a0), x0), vget_low_s8(b0), x1);
    let products1 = vmlal_s8(vmull_s8(vget_high_s8(a0), x0), vget_high_s8(b0), x1);
    let products2 = vmlal_s8(vmull_s8(vget_low_s8(a1), x0), vget_low_s8(b1), x1);
    let products3 = vmlal_s8(vmull_s8(vget_high_s8(a1), x0), vget_high_s8(b1), x1);
    [
        vpadalq_s16(sums[0], products0),
        vpadalq_s16(sums[1], products1),
        vpadalq_s16(sums[2], products2),
        vpadalq_s16(sums[3], products3),
    ]
}

/// Quantizes an input as upstream's NEON loop does, tail included.
///
/// `127*x` is rounded to nearest-even, then narrowed by truncation.
#[cfg(target_arch = "aarch64")]
#[inline]
fn quantize_neon(x: f32) -> i8 {
    float::roundevenf(127.0f32 * x) as i32 as i16 as i8
}

/// Quantizes an input as upstream's NEON loop does, tail included.
///
/// `127*x` with 8 fraction bits is rounded with ties up, then narrowed by
/// truncation.
#[cfg(target_arch = "arm")]
#[inline]
fn quantize_neon(x: f32) -> i8 {
    let fixed = (127.0f32 * x * 256.0) as i32;
    ((i64::from(fixed) + 128) >> 8) as i8
}

/// Quantizes `src` into `dst[..src.len()]` as upstream's NEON loop does.
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn quantize_inputs(dst: &mut [i8], src: &[f32]) {
    let const127 = vdupq_n_f32(127.0);
    let mut ds = dst[..src.len()].chunks_exact_mut(8);
    let mut ss = src.chunks_exact(8);
    for (d8, s8) in ds.by_ref().zip(ss.by_ref()) {
        let xi0 = vcvtnq_s32_f32(vmulq_f32(const127, ld1q_f32(s8, 0)));
        let xi4 = vcvtnq_s32_f32(vmulq_f32(const127, ld1q_f32(s8, 4)));
        let x_short = vcombine_s16(vmovn_s32(xi0), vmovn_s32(xi4));
        st1_s8(d8, 0, vmovn_s16(x_short));
    }
    for (d, &s) in ds.into_remainder().iter_mut().zip(ss.remainder()) {
        *d = quantize_neon(s);
    }
}

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, with NEON.
///
/// Uses signed i8 quantization: `round(127 * x)`.
// Upstream C: dnn/vec_neon.h:cgemv8x4
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn cgemv8x4_neon(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // Most layers have at most 384 inputs, and clearing the large buffer takes time.
    let (mut small, mut large);
    let xq: &mut [i8] = if cols <= 384 {
        small = [0; 384];
        &mut small[..cols]
    } else {
        large = [0; MAX_INPUTS];
        &mut large[..cols]
    };
    quantize_inputs(xq, &_x[..cols]);

    let paired = if has_minimum(xq) { 0 } else { cols / 8 * 8 };
    let (x_pairs, x_rest) = xq.split_at(paired);

    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let (w_pairs, w_rest) = wrow.split_at(8 * paired);
        let mut sums = [vdupq_n_s32(0); 4];
        for (x8, w64) in x_pairs.chunks_exact(8).zip(w_pairs.chunks_exact(64)) {
            sums = add_products(sums, w64, [dup_s8x4(x8, 0), dup_s8x4(x8, 4)]);
        }
        let mut acc0 = vpaddq_s32(sums[0], sums[1]);
        let mut acc1 = vpaddq_s32(sums[2], sums[3]);

        for (x4, w32) in x_rest.chunks_exact(4).zip(w_rest.chunks_exact(32)) {
            let vx = dup_s8x4(x4, 0);
            acc0 = vdotprod_emulated(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_emulated(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

// =========================================================================
// Sparse int8 GEMV
// =========================================================================

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, with NEON.
// Upstream C: dnn/vec_neon.h:sparse_cgemv8x4
#[target_feature(enable = "neon")]
#[cfg_attr(target_arch = "arm", target_feature(enable = "v7"))]
pub(super) fn sparse_cgemv8x4_neon(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    // The 4 spare bytes let a position masked to MAX_INPUTS - 1 read 4 bytes in bounds. The
    // SparseIndex keeps every position below cols, so the mask never changes one.
    let mut x = [0i8; MAX_INPUTS + 4];
    quantize_inputs(&mut x, &_x[..cols]);
    let at = |pos: i32| pos as usize & (MAX_INPUTS - 1);
    let is_paired = !has_minimum(&x[..cols]);

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let paired = if is_paired { ids.len() / 2 * 2 } else { 0 };
        let (id_pairs, id_rest) = ids.split_at(paired);
        let (w_pairs, w_rest) = wg.split_at(32 * paired);
        let mut sums = [vdupq_n_s32(0); 4];
        for (pos, w64) in id_pairs.chunks_exact(2).zip(w_pairs.chunks_exact(64)) {
            let x_pair = [dup_s8x4(&x, at(pos[0])), dup_s8x4(&x, at(pos[1]))];
            sums = add_products(sums, w64, x_pair);
        }
        let mut acc0 = vpaddq_s32(sums[0], sums[1]);
        let mut acc1 = vpaddq_s32(sums[2], sums[3]);

        for (&pos, w32) in id_rest.iter().zip(w_rest.chunks_exact(32)) {
            let vx = dup_s8x4(&x, at(pos));
            acc0 = vdotprod_emulated(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_emulated(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}
