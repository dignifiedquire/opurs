//! aarch64 NEON SIMD implementations for DNN vector primitives.
//!
//! NEON is always available on aarch64, so these are selected at compile time
//! (no runtime detection needed).
//!
//! Port of `dnn/vec_neon.h`.

use core::arch::{aarch64::*, asm};

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "neon")]
#[inline]
fn ld1q_f32(v: &[f32], i: usize) -> float32x4_t {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the load reads.
    unsafe { vld1q_f32(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "neon")]
#[inline]
fn st1q_f32(v: &mut [f32], i: usize, a: float32x4_t) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the store writes.
    unsafe { vst1q_f32(v.as_mut_ptr(), a) }
}

/// Loads the 16 bytes of `v[i..i + 16]`.
#[target_feature(enable = "neon")]
#[inline]
fn ld1q_s8(v: &[i8], i: usize) -> int8x16_t {
    let v = &v[i..i + 16];
    // SAFETY: `v` holds the 16 bytes the load reads.
    unsafe { vld1q_s8(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 8]`.
#[target_feature(enable = "neon")]
#[inline]
fn st1_s8(v: &mut [i8], i: usize, a: int8x8_t) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 bytes the store writes.
    unsafe { vst1_s8(v.as_mut_ptr(), a) }
}

/// Broadcasts the 4 bytes of `v[i..i + 4]` to every 32-bit lane.
#[target_feature(enable = "neon")]
#[inline]
fn dup_s8x4(v: &[i8], i: usize) -> int8x16_t {
    let v = &v[i..i + 4];
    let word = i32::from_ne_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
    vreinterpretq_s8_s32(vdupq_n_s32(word))
}

// =========================================================================
// Activation helpers
// =========================================================================

/// NEON fast exp approximation (4-wide).
/// Port of `vec_neon.h:exp4_approx`.
#[target_feature(enable = "neon")]
#[allow(clippy::approx_constant, clippy::excessive_precision)] // Keep upstream numeric literals bit-exact.
fn exp4_approx(x: float32x4_t) -> float32x4_t {
    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-88.0));

    // exp(x) = exp2(x/log(2)); add 127 for the exponent later
    // C remaps vmlaq_f32 → vfmaq_f32 when __ARM_FEATURE_FMA is defined.
    // We use vfmaq_f32 explicitly to match.
    let x = vfmaq_f32(vdupq_n_f32(127.0), x, vdupq_n_f32(1.44269504));

    // Split into integer and fractional parts
    let i = vcvtq_s32_f32(x);
    let xf = vcvtq_f32_s32(i);
    let x = vsubq_f32(x, xf);

    let k0 = vdupq_n_f32(0.99992522);
    let k1 = vdupq_n_f32(0.69583354);
    let k2 = vdupq_n_f32(0.22606716);
    let k3 = vdupq_n_f32(0.078024523);
    let y = vfmaq_f32(k0, x, vfmaq_f32(k1, x, vfmaq_f32(k2, k3, x)));

    // Compute 2^i by shifting integer into exponent bits
    let exponent = vreinterpretq_f32_s32(vshlq_n_s32::<23>(i));
    vmulq_f32(y, exponent)
}

/// NEON fast tanh approximation (4-wide).
/// Port of `vec_neon.h:tanh4_approx`.
#[target_feature(enable = "neon")]
#[allow(clippy::approx_constant, clippy::excessive_precision)] // Keep upstream numeric literals bit-exact.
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
    let num = vfmaq_f32(n0, x2, vfmaq_f32(n1, n2, x2));
    let den = vfmaq_f32(d0, x2, vfmaq_f32(d1, d2, x2));
    let num = vmulq_f32(num, x);
    let den = vrecpeq_f32(den);
    let num = vmulq_f32(num, den);
    vmaxq_f32(min_out, vminq_f32(max_out, num))
}

/// NEON fast sigmoid approximation (4-wide).
/// Port of `vec_neon.h:sigmoid4_approx`.
#[target_feature(enable = "neon")]
#[allow(clippy::excessive_precision)] // Keep upstream numeric literals bit-exact.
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
    let num = vfmaq_f32(n0, x2, vfmaq_f32(n1, n2, x2));
    let den = vfmaq_f32(d0, x2, vfmaq_f32(d1, d2, x2));
    let num = vmulq_f32(num, x);
    let den = vrecpeq_f32(den);
    let num = vfmaq_f32(half, num, den);
    vmaxq_f32(min_out, vminq_f32(max_out, num))
}

// =========================================================================
// Scalar wrappers via NEON (matching C vec_neon.h behavior)
// =========================================================================
// On aarch64, C's vec_neon.h redefines `lpcnet_exp`, `tanh_approx`, and
// `sigmoid_approx` to broadcast the scalar into a NEON register, call the
// 4-wide approximation (with FMA + vrecpe), and extract lane 0. This gives
// different results than the scalar code due to FMA and approximate reciprocal.

/// Scalar lpcnet_exp via NEON exp4_approx.
/// Port of `vec_neon.h:lpcnet_exp` (NEON override).
#[target_feature(enable = "neon")]
pub(super) fn lpcnet_exp_neon(x: f32) -> f32 {
    let xv = vdupq_n_f32(x);
    let yv = exp4_approx(xv);
    vgetq_lane_f32(yv, 0)
}

/// Scalar tanh_approx via NEON tanh4_approx.
/// Port of `vec_neon.h:tanh_approx` (NEON override).
#[target_feature(enable = "neon")]
pub(super) fn tanh_approx_neon(x: f32) -> f32 {
    let xv = vdupq_n_f32(x);
    let yv = tanh4_approx(xv);
    vgetq_lane_f32(yv, 0)
}

/// Scalar sigmoid_approx via NEON sigmoid4_approx.
/// Port of `vec_neon.h:sigmoid_approx` (NEON override).
#[target_feature(enable = "neon")]
pub(super) fn sigmoid_approx_neon(x: f32) -> f32 {
    let xv = vdupq_n_f32(x);
    let yv = sigmoid4_approx(xv);
    vgetq_lane_f32(yv, 0)
}

// =========================================================================
// Batch activation functions
// =========================================================================

/// NEON batch tanh approximation.
/// Port of `vec_neon.h:vec_tanh`.
#[target_feature(enable = "neon")]
pub(super) fn vec_tanh_neon(y: &mut [f32], x: &[f32]) {
    let n = x.len().min(y.len());
    let mut xs = x[..n].chunks_exact(4);
    let mut ys = y[..n].chunks_exact_mut(4);
    for (x4, y4) in xs.by_ref().zip(ys.by_ref()) {
        st1q_f32(y4, 0, tanh4_approx(ld1q_f32(x4, 0)));
    }
    // Scalar tail: C uses lpcnet_exp (NEON version) based formula
    for (yi, &xi) in ys.into_remainder().iter_mut().zip(xs.remainder()) {
        let ex2 = lpcnet_exp_neon(2.0 * xi);
        *yi = (ex2 - 1.0) / (ex2 + 1.0);
    }
}

/// NEON batch sigmoid approximation.
/// Port of `vec_neon.h:vec_sigmoid`.
#[target_feature(enable = "neon")]
pub(super) fn vec_sigmoid_neon(y: &mut [f32], x: &[f32]) {
    let n = x.len().min(y.len());
    let mut xs = x[..n].chunks_exact(4);
    let mut ys = y[..n].chunks_exact_mut(4);
    for (x4, y4) in xs.by_ref().zip(ys.by_ref()) {
        st1q_f32(y4, 0, sigmoid4_approx(ld1q_f32(x4, 0)));
    }
    // Scalar tail: C uses lpcnet_exp (NEON version) based formula
    for (yi, &xi) in ys.into_remainder().iter_mut().zip(xs.remainder()) {
        let ex = lpcnet_exp_neon(xi);
        *yi = ex / (ex + 1.0);
    }
}

/// NEON batch softmax (unnormalized exp).
/// Port of `vec_neon.h:softmax`.
#[target_feature(enable = "neon")]
pub(super) fn softmax_neon(y: &mut [f32], x: &[f32]) {
    let n = x.len().min(y.len());
    let mut xs = x[..n].chunks_exact(4);
    let mut ys = y[..n].chunks_exact_mut(4);
    for (x4, y4) in xs.by_ref().zip(ys.by_ref()) {
        st1q_f32(y4, 0, exp4_approx(ld1q_f32(x4, 0)));
    }
    // Scalar tail: use NEON lpcnet_exp for consistency
    for (yi, &xi) in ys.into_remainder().iter_mut().zip(xs.remainder()) {
        *yi = lpcnet_exp_neon(xi);
    }
}

// =========================================================================
// Dense float GEMV
// =========================================================================

/// NEON dense float matrix-vector multiply: out = weights^T * x.
/// Port of `vec_neon.h:sgemv` (dispatches to sgemv16x1/sgemv8x1).
#[target_feature(enable = "neon")]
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

/// NEON sgemv for 16-aligned rows.
/// Port of `vec_neon.h:sgemv16x1`.
#[target_feature(enable = "neon")]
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
            y0_3 = vfmaq_f32(y0_3, ld1q_f32(w, 0), xj);
            y4_7 = vfmaq_f32(y4_7, ld1q_f32(w, 4), xj);
            y8_11 = vfmaq_f32(y8_11, ld1q_f32(w, 8), xj);
            y12_15 = vfmaq_f32(y12_15, ld1q_f32(w, 12), xj);
        }

        st1q_f32(out, i, y0_3);
        st1q_f32(out, i + 4, y4_7);
        st1q_f32(out, i + 8, y8_11);
        st1q_f32(out, i + 12, y12_15);

        i += 16;
    }
}

/// NEON sgemv for 8-aligned rows.
/// Port of `vec_neon.h:sgemv8x1`.
#[target_feature(enable = "neon")]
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
            y0_3 = vfmaq_f32(y0_3, ld1q_f32(w, 0), xj);
            y4_7 = vfmaq_f32(y4_7, ld1q_f32(w, 4), xj);
        }

        st1q_f32(out, i, y0_3);
        st1q_f32(out, i + 4, y4_7);

        i += 8;
    }
}

// =========================================================================
// Sparse float GEMV
// =========================================================================

/// NEON sparse float matrix-vector multiply (8x4 block sparse).
/// Port of `vec_neon.h:sparse_sgemv8x4`, a scalar loop that rounds each product before adding
/// it, so this multiplies and adds separately instead of using fused operations.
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

/// NEON dotprod emulation (no DOTPROD extension required).
/// Computes dot product of int8x16 vectors and accumulates into int32x4.
/// Port of `vec_neon.h:vdotprod` (non-DOTPROD path).
#[inline]
#[target_feature(enable = "neon")]
fn vdotprod_emulated(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    vpadalq_s16(
        acc,
        vpaddq_s16(
            vmull_s8(vget_low_s8(a), vget_low_s8(b)),
            vmull_high_s8(a, b),
        ),
    )
}

/// DOTPROD native implementation of int8x16 dot product accumulate.
/// Port of `vec_neon.h:vdotprod` under `__ARM_FEATURE_DOTPROD`.
#[inline]
#[target_feature(enable = "dotprod")]
fn vdotprod_native(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut out = acc;
    // SAFETY: this function enables `dotprod`, so `sdot` exists, and the instruction reads and
    // writes only the three vector registers given here.
    unsafe {
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
    }
    out
}

/// Quantizes an input as upstream's NEON loop does, tail included: `127*x` rounded to
/// nearest-even, then narrowed by truncation.
#[inline]
fn quantize_neon(x: f32) -> i8 {
    (127.0f32 * x).round_ties_even() as i32 as i16 as i8
}

const MAX_INPUTS: usize = 2048;

/// Quantizes `src` into `dst[..src.len()]` as upstream's NEON loop does.
#[target_feature(enable = "neon")]
fn quantize_inputs(dst: &mut [i8], src: &[f32]) {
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

/// NEON dense int8 matrix-vector multiply (8x4 blocking).
/// Port of `vec_neon.h:cgemv8x4`.
///
/// Uses signed i8 quantization: round(127 * x).
#[target_feature(enable = "neon")]
pub(super) fn cgemv8x4_neon(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    let mut x = [0i8; MAX_INPUTS];
    quantize_inputs(&mut x, &_x[..cols]);
    let xq = &x[..cols];

    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        // Unrolled by 2
        let xs = xq.chunks_exact(8);
        let ws = wrow.chunks_exact(64);
        let (xr, wr) = (xs.remainder(), ws.remainder());
        for (x8, w64) in xs.zip(ws) {
            let vx0 = dup_s8x4(x8, 0);
            acc0 = vdotprod_emulated(acc0, ld1q_s8(w64, 0), vx0);
            acc1 = vdotprod_emulated(acc1, ld1q_s8(w64, 16), vx0);

            let vx1 = dup_s8x4(x8, 4);
            acc2 = vdotprod_emulated(acc2, ld1q_s8(w64, 32), vx1);
            acc3 = vdotprod_emulated(acc3, ld1q_s8(w64, 48), vx1);
        }

        acc0 = vaddq_s32(acc0, acc2);
        acc1 = vaddq_s32(acc1, acc3);

        for (x4, w32) in xr.chunks_exact(4).zip(wr.chunks_exact(32)) {
            let vx = dup_s8x4(x4, 0);
            acc0 = vdotprod_emulated(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_emulated(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

/// DOTPROD dispatch entry for dense int8 GEMV on aarch64.
///
/// Upstream has distinct RTCD slots for NEON vs DOTPROD. The Rust path keeps
/// a dedicated dispatch target and currently reuses the same implementation.
#[target_feature(enable = "dotprod")]
pub(super) fn cgemv8x4_dotprod(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    let mut x = [0i8; MAX_INPUTS];
    quantize_inputs(&mut x, &_x[..cols]);
    let xq = &x[..cols];

    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        // Unrolled by 2
        let xs = xq.chunks_exact(8);
        let ws = wrow.chunks_exact(64);
        let (xr, wr) = (xs.remainder(), ws.remainder());
        for (x8, w64) in xs.zip(ws) {
            let vx0 = dup_s8x4(x8, 0);
            acc0 = vdotprod_native(acc0, ld1q_s8(w64, 0), vx0);
            acc1 = vdotprod_native(acc1, ld1q_s8(w64, 16), vx0);

            let vx1 = dup_s8x4(x8, 4);
            acc2 = vdotprod_native(acc2, ld1q_s8(w64, 32), vx1);
            acc3 = vdotprod_native(acc3, ld1q_s8(w64, 48), vx1);
        }

        acc0 = vaddq_s32(acc0, acc2);
        acc1 = vaddq_s32(acc1, acc3);

        for (x4, w32) in xr.chunks_exact(4).zip(wr.chunks_exact(32)) {
            let vx = dup_s8x4(x4, 0);
            acc0 = vdotprod_native(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_native(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

// =========================================================================
// Sparse int8 GEMV
// =========================================================================

/// NEON sparse int8 matrix-vector multiply (8x4 block sparse).
/// Port of `vec_neon.h:sparse_cgemv8x4`.
#[target_feature(enable = "neon")]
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

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);

        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let vx = dup_s8x4(&x, at(pos));
            acc0 = vdotprod_emulated(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_emulated(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

/// DOTPROD dispatch entry for sparse int8 GEMV on aarch64.
///
/// Upstream has distinct RTCD slots for NEON vs DOTPROD. The Rust path keeps
/// a dedicated dispatch target and currently reuses the same implementation.
#[target_feature(enable = "dotprod")]
pub(super) fn sparse_cgemv8x4_dotprod(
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

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);

        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let vx = dup_s8x4(&x, at(pos));
            acc0 = vdotprod_native(acc0, ld1q_s8(w32, 0), vx);
            acc1 = vdotprod_native(acc1, ld1q_s8(w32, 16), vx);
        }

        st1q_f32(out8, 0, vmulq_f32(ld1q_f32(scale8, 0), vcvtq_f32_s32(acc0)));
        st1q_f32(out8, 4, vmulq_f32(ld1q_f32(scale8, 4), vcvtq_f32_s32(acc1)));
    }
}

#[cfg(test)]
mod tests {
    use rand_core::Rng;

    use super::*;
    use crate::{dnn::vec, test_rng::TestRng};

    fn gen_f32(len: usize, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(rng.next_f32());
        }
        v
    }

    fn gen_i8(len: usize, seed: u32) -> Vec<i8> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(((rng.next_u32() >> 16) as i8).wrapping_sub(64));
        }
        v
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn dotprod_dense_matches_scalar_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        let rows = 16usize;
        let cols = 24usize;
        let w = gen_i8(rows * cols, 1);
        let scale = gen_f32(rows, 2);
        let x = gen_f32(cols, 3);

        let mut out_scalar = vec![0.0f32; rows];
        let mut out_dotprod = vec![0.0f32; rows];

        vec::cgemv8x4_scalar(&mut out_scalar, &w, &scale, rows, cols, &x);
        // SAFETY: the test returned early unless runtime detection found DOTPROD.
        unsafe {
            cgemv8x4_dotprod(&mut out_dotprod, &w, &scale, rows, cols, &x);
        }

        for i in 0..rows {
            assert!(
                (out_scalar[i] - out_dotprod[i]).abs() <= 1e-3,
                "dense mismatch at {i}: scalar={} dotprod={}",
                out_scalar[i],
                out_dotprod[i]
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn dotprod_sparse_matches_scalar_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        let rows = 16usize;
        let cols = 24usize;
        let idx = vec![3, 0, 4, 8, 3, 4, 12, 16];
        let w = gen_i8(3 * 32 * 2, 11);
        let scale = gen_f32(rows, 12);
        let x = gen_f32(cols, 13);

        let mut out_scalar = vec![0.0f32; rows];
        let mut out_dotprod = vec![0.0f32; rows];

        vec::sparse_cgemv8x4_scalar(&mut out_scalar, &w, &idx, &scale, rows, cols, &x);
        // SAFETY: the test returned early unless runtime detection found DOTPROD.
        unsafe {
            sparse_cgemv8x4_dotprod(&mut out_dotprod, &w, &idx, &scale, rows, cols, &x);
        }

        for i in 0..rows {
            assert!(
                (out_scalar[i] - out_dotprod[i]).abs() <= 1e-3,
                "sparse mismatch at {i}: scalar={} dotprod={}",
                out_scalar[i],
                out_dotprod[i]
            );
        }
    }
}
