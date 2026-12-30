//! x86/x86_64 SSE2, SSE4.1 and AVX2+FMA implementations of the DNN vector primitives.
// Upstream C: `dnn/vec_avx.h`

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(feature = "deep-plc")]
use crate::dnn::kernels::conv2d_3x3_scalar;
use crate::dnn::kernels::{add_assign_scalar, quantize_to_u8};

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "sse")]
#[inline]
fn loadu_ps(v: &[f32], i: usize) -> __m128 {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the unaligned load reads.
    unsafe { _mm_loadu_ps(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "sse")]
#[inline]
fn storeu_ps(v: &mut [f32], i: usize, a: __m128) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the unaligned store writes.
    unsafe { _mm_storeu_ps(v.as_mut_ptr(), a) }
}

/// Loads `v[i..i + 8]`.
#[target_feature(enable = "avx")]
#[inline]
fn loadu_ps256(v: &[f32], i: usize) -> __m256 {
    let v = &v[i..i + 8];
    // SAFETY: `v` holds the 8 floats the unaligned load reads.
    unsafe { _mm256_loadu_ps(v.as_ptr()) }
}

/// Stores `a` into `v[i..i + 8]`.
#[target_feature(enable = "avx")]
#[inline]
fn storeu_ps256(v: &mut [f32], i: usize, a: __m256) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 floats the unaligned store writes.
    unsafe { _mm256_storeu_ps(v.as_mut_ptr(), a) }
}

/// Loads the 32 bytes of `v[i..i + 32]`.
#[target_feature(enable = "avx")]
#[inline]
fn loadu_si256(v: &[i8], i: usize) -> __m256i {
    let v = &v[i..i + 32];
    // SAFETY: `v` holds the 32 bytes the unaligned load reads.
    unsafe { _mm256_loadu_si256(v.as_ptr().cast::<__m256i>()) }
}

/// Stores `a` into `v[i..i + 32]`.
#[target_feature(enable = "avx")]
#[inline]
fn storeu_si256(v: &mut [u8], i: usize, a: __m256i) {
    let v = &mut v[i..i + 32];
    // SAFETY: `v` holds the 32 bytes the unaligned store writes.
    unsafe { _mm256_storeu_si256(v.as_mut_ptr().cast::<__m256i>(), a) }
}

/// Broadcasts the 4 bytes of `v[i..i + 4]` to every 32-bit lane.
#[target_feature(enable = "avx2")]
#[inline]
fn broadcast_u8x4(v: &[u8], i: usize) -> __m256i {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 bytes the unaligned load reads.
    _mm256_broadcastd_epi32(unsafe { _mm_loadu_si32(v.as_ptr()) })
}

/// Loads the 16 bytes of `v[i..i + 16]`.
#[target_feature(enable = "sse2")]
#[inline]
fn loadu_si128(v: &[i8], i: usize) -> __m128i {
    let v = &v[i..i + 16];
    // SAFETY: `v` holds the 16 bytes the unaligned load reads.
    unsafe { _mm_loadu_si128(v.as_ptr().cast::<__m128i>()) }
}

/// Broadcasts the 4 bytes of `v[i..i + 4]` to every 32-bit lane.
#[target_feature(enable = "sse2")]
#[inline]
fn set1_u8x4(v: &[u8], i: usize) -> __m128i {
    let v = &v[i..i + 4];
    _mm_set1_epi32(i32::from_ne_bytes([v[0], v[1], v[2], v[3]]))
}

// =========================================================================
// Activation helpers
// =========================================================================

/// Approximates e^x via IEEE 754 bit manipulation, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:exp8_approx (AVX2 path)
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
fn exp8_approx(x: __m256) -> __m256 {
    let k0 = _mm256_set1_ps(0.99992522);
    let k1 = _mm256_set1_ps(0.69583354);
    let k2 = _mm256_set1_ps(0.22606716);
    let k3 = _mm256_set1_ps(0.078024523);
    let log2_e = _mm256_set1_ps(1.44269504);
    let max_in = _mm256_set1_ps(50.0);
    let min_in = _mm256_set1_ps(-50.0);

    let x = _mm256_mul_ps(x, log2_e);
    let x = _mm256_max_ps(min_in, _mm256_min_ps(max_in, x));
    let xf = _mm256_floor_ps(x);
    let i = _mm256_cvtps_epi32(xf);
    let x = _mm256_sub_ps(x, xf);

    // Polynomial: K0 + x*(K1 + x*(K2 + x*K3))
    let y = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(k3, x, k2), x, k1), x, k0);

    // Multiply by 2^i via exponent bit manipulation
    let i = _mm256_slli_epi32(i, 23);
    _mm256_castsi256_ps(_mm256_add_epi32(i, _mm256_castps_si256(y)))
}

/// Approximates tanh() using a Pade-like rational function.
///
/// `tanh(x) ~= x * (N0 + N1*x^2 + N2*x^4)/(D0 + D1*x^2 + D2*x^4)`, subject to
/// the +/- 1 bounds.
///
/// The coefficients were determined by gradient descent trying to minimize the
/// maximum deviation over the whole range (this is only possible because of the
/// bounds). The result is within 5e-4. The error is dominated by the reciprocal
/// approximation (the max error of the rational function is around 6e-5).
// Upstream C: dnn/vec_avx.h:tanh8_approx
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn tanh8_approx(x: __m256) -> __m256 {
    let n0 = _mm256_set1_ps(952.52801514);
    let n1 = _mm256_set1_ps(96.39235687);
    let n2 = _mm256_set1_ps(0.60863042);
    let d0 = _mm256_set1_ps(952.72399902);
    let d1 = _mm256_set1_ps(413.36801147);
    let d2 = _mm256_set1_ps(11.88600922);
    let max_out = _mm256_set1_ps(1.0);
    let min_out = _mm256_set1_ps(-1.0);

    let x2 = _mm256_mul_ps(x, x);
    let num = _mm256_fmadd_ps(_mm256_fmadd_ps(n2, x2, n1), x2, n0);
    let den = _mm256_fmadd_ps(_mm256_fmadd_ps(d2, x2, d1), x2, d0);
    let num = _mm256_mul_ps(num, x);
    let den = _mm256_rcp_ps(den);
    let num = _mm256_mul_ps(num, den);
    _mm256_max_ps(min_out, _mm256_min_ps(max_out, num))
}

/// Approximates the sigmoid function using a Pade-like rational function.
///
/// `1/(1+exp(-x)) ~= 0.5 + x * (N0 + N1*x^2 + N2*x^4)/(D0 + D1*x^2 + D2*x^4)`,
/// subject to the [0, 1] bounds.
///
/// The coefficients are directly derived by dividing the tanh() coefficients by
/// powers of two to get the correct scaling. The result is within 3e-4. The
/// error is dominated by the reciprocal approximation (the max error of the
/// rational function is around 3e-5).
// Upstream C: dnn/vec_avx.h:sigmoid8_approx
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn sigmoid8_approx(x: __m256) -> __m256 {
    let n0 = _mm256_set1_ps(238.13200378);
    let n1 = _mm256_set1_ps(6.02452230);
    let n2 = _mm256_set1_ps(0.00950985);
    let d0 = _mm256_set1_ps(952.72399902);
    let d1 = _mm256_set1_ps(103.34200287);
    let d2 = _mm256_set1_ps(0.74287558);
    let half = _mm256_set1_ps(0.5);
    let max_out = _mm256_set1_ps(1.0);
    let min_out = _mm256_set1_ps(0.0);

    let x2 = _mm256_mul_ps(x, x);
    let num = _mm256_fmadd_ps(_mm256_fmadd_ps(n2, x2, n1), x2, n0);
    let den = _mm256_fmadd_ps(_mm256_fmadd_ps(d2, x2, d1), x2, d0);
    let num = _mm256_mul_ps(num, x);
    let den = _mm256_rcp_ps(den);
    let num = _mm256_fmadd_ps(num, den, half);
    _mm256_max_ps(min_out, _mm256_min_ps(max_out, num))
}

/// Approximates tanh() using a Pade-like rational function, with SSE2.
// Upstream C: dnn/vec_avx.h:tanh4_approx (non-AVX path)
#[target_feature(enable = "sse2")]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn tanh4_approx_sse2(x: __m128) -> __m128 {
    let n0 = _mm_set1_ps(952.52801514);
    let n1 = _mm_set1_ps(96.39235687);
    let n2 = _mm_set1_ps(0.60863042);
    let d0 = _mm_set1_ps(952.72399902);
    let d1 = _mm_set1_ps(413.36801147);
    let d2 = _mm_set1_ps(11.88600922);
    let max_out = _mm_set1_ps(1.0);
    let min_out = _mm_set1_ps(-1.0);

    let x2 = _mm_mul_ps(x, x);
    let num = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(n2, x2), n1), x2), n0);
    let den = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(d2, x2), d1), x2), d0);
    let num = _mm_mul_ps(num, x);
    let den = _mm_rcp_ps(den);
    let num = _mm_mul_ps(num, den);
    _mm_max_ps(min_out, _mm_min_ps(max_out, num))
}

/// Approximates the sigmoid function using a Pade-like rational function, with SSE2.
// Upstream C: dnn/vec_avx.h:sigmoid4_approx (non-AVX path)
#[target_feature(enable = "sse2")]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
fn sigmoid4_approx_sse2(x: __m128) -> __m128 {
    let n0 = _mm_set1_ps(238.13200378);
    let n1 = _mm_set1_ps(6.02452230);
    let n2 = _mm_set1_ps(0.00950985);
    let d0 = _mm_set1_ps(952.72399902);
    let d1 = _mm_set1_ps(103.34200287);
    let d2 = _mm_set1_ps(0.74287558);
    let half = _mm_set1_ps(0.5);
    let max_out = _mm_set1_ps(1.0);
    let min_out = _mm_set1_ps(0.0);

    let x2 = _mm_mul_ps(x, x);
    let num = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(n2, x2), n1), x2), n0);
    let den = _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(d2, x2), d1), x2), d0);
    let num = _mm_mul_ps(num, x);
    let den = _mm_rcp_ps(den);
    let num = _mm_add_ps(_mm_mul_ps(num, den), half);
    _mm_max_ps(min_out, _mm_min_ps(max_out, num))
}

/// Approximates e^x via IEEE 754 bit manipulation, with SSE2.
// Upstream C: dnn/vec_avx.h:exp4_approx (non-AVX2 path)
#[target_feature(enable = "sse2")]
#[allow(clippy::approx_constant, reason = "keeps the C literals")]
fn exp4_approx_sse2(x: __m128) -> __m128 {
    let k0 = _mm_set1_ps(0.999_925_2);
    let k1 = _mm_set1_ps(0.69583354);
    let k2 = _mm_set1_ps(0.22606716);
    let k3 = _mm_set1_ps(0.078_024_52);
    let log2_e = _mm_set1_ps(1.442_695);
    let max_in = _mm_set1_ps(50.0);
    let min_in = _mm_set1_ps(-50.0);
    let mask = _mm_set1_epi32(0x7fff_ffffu32 as i32);

    let x = _mm_mul_ps(x, log2_e);
    let x = _mm_max_ps(min_in, _mm_min_ps(max_in, x));

    // C emulates floor(x) as cvtps_epi32(x - 0.5) in its SSE4.1 build as well, because
    // vec_avx.h tests `__SSE_4_1__`, a macro no compiler defines.
    let half = _mm_set1_ps(0.5);
    let xf = _mm_cvtepi32_ps(_mm_cvtps_epi32(_mm_sub_ps(x, half)));
    let i = _mm_cvtps_epi32(xf);
    let x = _mm_sub_ps(x, xf);

    let y = _mm_add_ps(
        _mm_mul_ps(
            _mm_add_ps(_mm_mul_ps(_mm_add_ps(_mm_mul_ps(k3, x), k2), x), k1),
            x,
        ),
        k0,
    );
    let i = _mm_slli_epi32(i, 23);
    _mm_castsi128_ps(_mm_and_si128(mask, _mm_add_epi32(i, _mm_castps_si128(y))))
}

// =========================================================================
// Scalar activation via broadcast-and-extract (matching C vec_avx.h)
// =========================================================================
// On x86 with AVX, C's scalar tanh_approx/sigmoid_approx/lpcnet_exp broadcast
// into __m256, call the 8-wide SIMD version, and extract lane 0. This produces
// slightly different results than a pure scalar implementation because the SIMD
// versions use _mm256_rcp_ps (approximate reciprocal, ~12-bit precision) instead
// of true division, and exp8_approx omits the sign-bit mask that scalar lpcnet_exp2
// applies. We must match this behavior for bit-exactness with C.

/// Approximates tanh() of a single value with [`tanh8_approx`].
// Upstream C: dnn/vec_avx.h:tanh_approx (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
#[must_use]
pub(super) fn tanh_approx_avx2(x: f32) -> f32 {
    let xv = _mm256_set1_ps(x);
    let yv = tanh8_approx(xv);
    _mm_cvtss_f32(_mm256_castps256_ps128(yv))
}

/// Approximates the sigmoid function of a single value with [`sigmoid8_approx`].
// Upstream C: dnn/vec_avx.h:sigmoid_approx (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
#[must_use]
pub(super) fn sigmoid_approx_avx2(x: f32) -> f32 {
    let xv = _mm256_set1_ps(x);
    let yv = sigmoid8_approx(xv);
    _mm_cvtss_f32(_mm256_castps256_ps128(yv))
}

/// Approximates tanh() of a single value with [`tanh4_approx_sse2`].
// Upstream C: dnn/vec_avx.h:tanh_approx (non-AVX path)
#[target_feature(enable = "sse2")]
#[must_use]
pub(super) fn tanh_approx_sse2(x: f32) -> f32 {
    let xv = _mm_set1_ps(x);
    let yv = tanh4_approx_sse2(xv);
    _mm_cvtss_f32(yv)
}

/// Approximates the sigmoid function of a single value with [`sigmoid4_approx_sse2`].
// Upstream C: dnn/vec_avx.h:sigmoid_approx (non-AVX path)
#[target_feature(enable = "sse2")]
#[must_use]
pub(super) fn sigmoid_approx_sse2(x: f32) -> f32 {
    let xv = _mm_set1_ps(x);
    let yv = sigmoid4_approx_sse2(xv);
    _mm_cvtss_f32(yv)
}

/// Approximates e^x for a single value with [`exp8_approx`].
// Upstream C: dnn/vec_avx.h:lpcnet_exp (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
#[must_use]
pub(super) fn exp_approx_avx2(x: f32) -> f32 {
    let xv = _mm256_set1_ps(x);
    let yv = exp8_approx(xv);
    _mm_cvtss_f32(_mm256_castps256_ps128(yv))
}

/// Approximates e^x for a single value with [`exp4_approx_sse2`].
// Upstream C: dnn/vec_avx.h:lpcnet_exp (non-AVX path)
#[target_feature(enable = "sse2")]
#[must_use]
pub(super) fn exp_approx_sse2(x: f32) -> f32 {
    let xv = _mm_set1_ps(x);
    let yv = exp4_approx_sse2(xv);
    _mm_cvtss_f32(yv)
}

// =========================================================================
// Batch activation functions
// =========================================================================

/// Approximates tanh() for a slice, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:vec_tanh (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn vec_tanh_avx2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(8);
    for chunk in chunks.by_ref() {
        storeu_ps256(chunk, 0, tanh8_approx(loadu_ps256(chunk, 0)));
    }
    // Scalar tail: use broadcast-and-extract to match C's vec_avx.h which
    // redefines tanh_approx to use tanh8_approx (with _mm256_rcp_ps).
    for v in chunks.into_remainder() {
        *v = tanh_approx_avx2(*v);
    }
}

/// Approximates the sigmoid function for a slice, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:vec_sigmoid (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn vec_sigmoid_avx2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(8);
    for chunk in chunks.by_ref() {
        storeu_ps256(chunk, 0, sigmoid8_approx(loadu_ps256(chunk, 0)));
    }
    // Scalar tail: use broadcast-and-extract to match C's vec_avx.h.
    for v in chunks.into_remainder() {
        *v = sigmoid_approx_avx2(*v);
    }
}

/// Approximates tanh() for a slice, with SSE2.
// Upstream C: dnn/vec_avx.h:vec_tanh (non-AVX path)
#[target_feature(enable = "sse2")]
pub(super) fn vec_tanh_sse2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        storeu_ps(chunk, 0, tanh4_approx_sse2(loadu_ps(chunk, 0)));
    }
    for v in chunks.into_remainder() {
        *v = tanh_approx_sse2(*v);
    }
}

/// Approximates the sigmoid function for a slice, with SSE2.
// Upstream C: dnn/vec_avx.h:vec_sigmoid (non-AVX path)
#[target_feature(enable = "sse2")]
pub(super) fn vec_sigmoid_sse2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        storeu_ps(chunk, 0, sigmoid4_approx_sse2(loadu_ps(chunk, 0)));
    }
    for v in chunks.into_remainder() {
        *v = sigmoid_approx_sse2(*v);
    }
}

/// Computes the unnormalized softmax of a slice, exp() of each value, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:softmax (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn softmax_avx2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(8);
    for chunk in chunks.by_ref() {
        storeu_ps256(chunk, 0, exp8_approx(loadu_ps256(chunk, 0)));
    }
    // Scalar tail: use broadcast-and-extract to match C's vec_avx.h.
    for v in chunks.into_remainder() {
        *v = exp_approx_avx2(*v);
    }
}

/// Computes the unnormalized softmax of a slice, exp() of each value, with SSE2.
// Upstream C: dnn/vec_avx.h:softmax (non-AVX path)
#[target_feature(enable = "sse2")]
pub(super) fn softmax_sse2(x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        storeu_ps(chunk, 0, exp4_approx_sse2(loadu_ps(chunk, 0)));
    }
    for v in chunks.into_remainder() {
        *v = exp_approx_sse2(*v);
    }
}

// =========================================================================
// Dense float GEMV
// =========================================================================

/// Multiplies a dense float matrix with a vector: `out = weights * x`, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:sgemv (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn sgemv_avx2(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    let mut i = 0;

    // 16-row blocks
    while i + 16 <= rows {
        let mut vy0 = _mm256_setzero_ps();
        let mut vy8 = _mm256_setzero_ps();
        for (c, &xj) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let vxj = _mm256_set1_ps(xj);
            let w = &c[i..i + 16];
            vy0 = _mm256_fmadd_ps(loadu_ps256(w, 0), vxj, vy0);
            vy8 = _mm256_fmadd_ps(loadu_ps256(w, 8), vxj, vy8);
        }
        storeu_ps256(out, i, vy0);
        storeu_ps256(out, i + 8, vy8);
        i += 16;
    }

    // 8-row blocks
    while i + 8 <= rows {
        let mut vy0 = _mm256_setzero_ps();
        for (c, &xj) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let vxj = _mm256_set1_ps(xj);
            let vw = loadu_ps256(c, i);
            vy0 = _mm256_fmadd_ps(vw, vxj, vy0);
        }
        storeu_ps256(out, i, vy0);
        i += 8;
    }

    // 4-row blocks (SSE)
    while i + 4 <= rows {
        let mut vy0 = _mm_setzero_ps();
        for (c, &xj) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let vxj = _mm_set1_ps(xj);
            let vw = loadu_ps(c, i);
            vy0 = _mm_fmadd_ps(vw, vxj, vy0);
        }
        storeu_ps(out, i, vy0);
        i += 4;
    }

    // Scalar tail
    while i < rows {
        out[i] = 0.0;
        for (j, &xj) in x.iter().take(cols).enumerate() {
            out[i] += weights[j * col_stride + i] * xj;
        }
        i += 1;
    }
}

/// Multiplies a dense float matrix with a vector: `out = weights * x`, with SSE2.
// Upstream C: dnn/vec_avx.h:sgemv (non-AVX path)
#[target_feature(enable = "sse2")]
pub(super) fn sgemv_sse2(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    let mut i = 0;

    while i + 4 <= rows {
        let mut vy = _mm_setzero_ps();
        for (c, &xj) in weights.chunks_exact(col_stride).zip(&x[..cols]) {
            let vxj = _mm_set1_ps(xj);
            let vw = loadu_ps(c, i);
            vy = _mm_add_ps(vy, _mm_mul_ps(vw, vxj));
        }
        storeu_ps(out, i, vy);
        i += 4;
    }

    while i < rows {
        out[i] = 0.0;
        for (j, &xj) in x.iter().take(cols).enumerate() {
            out[i] += weights[j * col_stride + i] * xj;
        }
        i += 1;
    }
}

// =========================================================================
// Sparse float GEMV
// =========================================================================

/// Multiplies an 8x4 block-sparse float matrix with a vector, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:sparse_sgemv8x4 (AVX path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn sparse_sgemv8x4_avx2(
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
        let mut vy0 = _mm256_setzero_ps();

        for (&id, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let x4 = &x[id as usize..][..4];

            let vxj = _mm256_set1_ps(x4[0]);
            vy0 = _mm256_fmadd_ps(loadu_ps256(w32, 0), vxj, vy0);

            let vxj = _mm256_set1_ps(x4[1]);
            vy0 = _mm256_fmadd_ps(loadu_ps256(w32, 8), vxj, vy0);

            let vxj = _mm256_set1_ps(x4[2]);
            vy0 = _mm256_fmadd_ps(loadu_ps256(w32, 16), vxj, vy0);

            let vxj = _mm256_set1_ps(x4[3]);
            vy0 = _mm256_fmadd_ps(loadu_ps256(w32, 24), vxj, vy0);
        }

        storeu_ps256(out8, 0, vy0);
    }
}

/// Multiplies an 8x4 block-sparse float matrix with a vector, with SSE2.
// Upstream C: dnn/vec_avx.h:sparse_sgemv8x4 (non-AVX path)
#[target_feature(enable = "sse2")]
pub(super) fn sparse_sgemv8x4_sse2(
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
        let mut vy0 = _mm_setzero_ps();
        let mut vy1 = _mm_setzero_ps();

        for (&id, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let x4 = &x[id as usize..][..4];
            for (k, &xk) in x4.iter().enumerate() {
                let vx = _mm_set1_ps(xk);
                let vw0 = loadu_ps(w32, 8 * k);
                let vw1 = loadu_ps(w32, 8 * k + 4);
                vy0 = _mm_add_ps(vy0, _mm_mul_ps(vw0, vx));
                vy1 = _mm_add_ps(vy1, _mm_mul_ps(vw1, vx));
            }
        }

        storeu_ps(out8, 0, vy0);
        storeu_ps(out8, 4, vy1);
    }
}

// =========================================================================
// Dense int8 GEMV
// =========================================================================

/// Quantizes an input as upstream's AVX2 loop does, tail included.
///
/// The fused `127*x+127` is rounded to nearest-even, out-of-range values become `i32::MIN`,
/// and the two unsigned packs saturate through 16 bits.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
fn quantize_avx2(x: f32) -> u8 {
    let const127 = _mm_set_ss(127.0);
    let i = _mm_cvtss_si32(_mm_fmadd_ss(_mm_set_ss(x), const127, const127));
    (i.clamp(0, 65535) as u16 as i16).clamp(0, 255) as u8
}

/// Quantizes `src` to u8: `dst[i] = round(127 * src[i] + 127)`.
///
/// The sum is fused, ties round to even, and the result saturates as in
/// [`quantize_avx2`].
// Upstream C: dnn/vec_avx.h:vector_ps_to_epi8 (AVX2 path)
#[target_feature(enable = "avx2", enable = "fma")]
fn vector_ps_to_u8(dst: &mut [u8], src: &[f32], len: usize) {
    let const127 = _mm256_set1_ps(127.0);
    let mut i = 0;
    while i + 8 <= len {
        let xf = loadu_ps256(src, i);
        let xf = _mm256_fmadd_ps(xf, const127, const127);
        let xi = _mm256_cvtps_epi32(xf);
        // Pack i32 -> u16 -> u8 (unsigned saturation)
        let xi = _mm256_packus_epi32(xi, _mm256_setzero_si256());
        let xi = _mm256_permute4x64_epi64(xi, 0xD8);
        let xi = _mm256_packus_epi16(xi, _mm256_setzero_si256());
        // The result has 8 bytes in a scrambled order; fix with permute
        let xi = _mm256_permutevar8x32_epi32(xi, _mm256_setr_epi32(0, 1, 0, 0, 0, 0, 0, 0));
        storeu_si256(dst, i, xi);
        i += 8;
    }
    // Scalar tail
    while i < len {
        dst[i] = quantize_avx2(src[i]);
        i += 1;
    }
}

/// Adds the dot product of each 4 unsigned bytes of `a` with the signed bytes of `b` to `src`.
///
/// Each sum of two adjacent byte products saturates to 16 bits.
// Upstream C: dnn/vec_avx.h:opus_mm256_dpbusds_epi32
#[inline]
#[target_feature(enable = "avx2")]
fn dpbusds_avx2(src: __m256i, a: __m256i, b: __m256i) -> __m256i {
    let ones = _mm256_set1_epi16(1);
    let tmp = _mm256_maddubs_epi16(a, b);
    let tmp = _mm256_madd_epi16(tmp, ones);
    _mm256_add_epi32(src, tmp)
}

/// Adds the dot product of each 4 unsigned bytes of `a` with the signed bytes of `b` to `src`.
///
/// Each 32-bit sum is exact.
// Upstream C: dnn/vec_avx.h:mm_dpbusds_epi32 (SSE2 path)
#[inline]
#[target_feature(enable = "sse2")]
fn dpbusds_sse2(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    let ah = _mm_srli_epi16(a, 8);
    let bh = _mm_srai_epi16(b, 8);
    let al = _mm_srli_epi16(_mm_slli_epi16(a, 8), 8);
    let bl = _mm_srai_epi16(_mm_slli_epi16(b, 8), 8);
    let tmp = _mm_add_epi32(_mm_madd_epi16(ah, bh), _mm_madd_epi16(al, bl));
    _mm_add_epi32(src, tmp)
}

/// Adds the dot product of each 4 unsigned bytes of `a` with the signed bytes of `b` to `src`.
///
/// Each sum of two adjacent byte products saturates to 16 bits.
// Upstream C: dnn/vec_avx.h:opus_mm256_dpbusds_epi32 (SSSE3 path)
#[inline]
#[target_feature(enable = "ssse3")]
fn dpbusds_ssse3(src: __m128i, a: __m128i, b: __m128i) -> __m128i {
    let ones = _mm_set1_epi16(1);
    let tmp = _mm_maddubs_epi16(a, b);
    let tmp = _mm_madd_epi16(tmp, ones);
    _mm_add_epi32(src, tmp)
}

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, with AVX2 and FMA.
///
/// Uses unsigned u8 quantization, `round(127*x + 127)`, with dpbusds emulation.
// Upstream C: dnn/vec_avx.h:cgemv8x4 (AVX2 path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn cgemv8x4_avx2(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    // Most layers have at most 384 inputs, and clearing the large buffer takes time.
    let (mut small, mut large);
    let x: &mut [u8] = if cols <= 384 {
        // The quantizer writes up to 24 bytes behind the last block of 8 inputs.
        small = [0; 384 + 24];
        &mut small
    } else {
        large = [0; MAX_INPUTS];
        &mut large
    };
    vector_ps_to_u8(x, _x, cols);

    let xq = &x[..cols];
    let mut w = w;
    let mut outs = out[..rows].chunks_exact_mut(16);
    let mut scales = scale[..rows].chunks_exact(16);

    // C handles 8 rows at a time. With 16 rows each input is loaded half as often, and the
    // integer sums are the same in any order.
    for (out16, scale16) in outs.by_ref().zip(scales.by_ref()) {
        let (w0, rest) = w.split_at(8 * cols);
        let (w8, rest) = rest.split_at(8 * cols);
        w = rest;
        let mut vy0 = _mm256_setzero_si256();
        let mut vy8 = _mm256_setzero_si256();
        let ws = w0.chunks_exact(32).zip(w8.chunks_exact(32));
        for (x4, (w0, w8)) in xq.chunks_exact(4).zip(ws) {
            let vxj = broadcast_u8x4(x4, 0);
            vy0 = dpbusds_avx2(vy0, vxj, loadu_si256(w0, 0));
            vy8 = dpbusds_avx2(vy8, vxj, loadu_si256(w8, 0));
        }
        let vout0 = _mm256_mul_ps(_mm256_cvtepi32_ps(vy0), loadu_ps256(scale16, 0));
        let vout8 = _mm256_mul_ps(_mm256_cvtepi32_ps(vy8), loadu_ps256(scale16, 8));
        storeu_ps256(out16, 0, vout0);
        storeu_ps256(out16, 8, vout8);
    }

    // C runs its 16-column loop while at least 13 columns remain. Since cols is a multiple of
    // 4, that is while 16 remain.
    let outs = outs.into_remainder().chunks_exact_mut(8);
    for (out8, scale8) in outs.zip(scales.remainder().chunks_exact(8)) {
        let wrow = &w[..8 * cols];
        let mut vy0 = _mm256_setzero_si256();
        let xs = xq.chunks_exact(16);
        let ws = wrow.chunks_exact(128);
        let (xr, wr) = (xs.remainder(), ws.remainder());
        for (x16, w128) in xs.zip(ws) {
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(x16, 0), loadu_si256(w128, 0));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(x16, 4), loadu_si256(w128, 32));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(x16, 8), loadu_si256(w128, 64));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(x16, 12), loadu_si256(w128, 96));
        }
        for (x4, w32) in xr.chunks_exact(4).zip(wr.chunks_exact(32)) {
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(x4, 0), loadu_si256(w32, 0));
        }
        let vout = _mm256_cvtepi32_ps(vy0);
        storeu_ps256(out8, 0, _mm256_mul_ps(vout, loadu_ps256(scale8, 0)));
    }
}

// C unrolls the block loops of the SSE kernels below 4 times. Each block's dot product is added
// to the sums on its own, so the unrolling does not change the result.

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, with SSE2.
// Upstream C: dnn/vec_avx.h:cgemv8x4 (SSE2 path)
#[target_feature(enable = "sse2")]
pub(super) fn cgemv8x4_sse2(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    let mut x = [0u8; MAX_INPUTS];
    for (xi, &v) in x.iter_mut().zip(&_x[..cols]) {
        *xi = quantize_to_u8(v);
    }

    let xq = &x[..cols];
    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let mut vy0 = _mm_setzero_si128();
        let mut vy4 = _mm_setzero_si128();
        for (x4, w32) in xq.chunks_exact(4).zip(wrow.chunks_exact(32)) {
            let vx = set1_u8x4(x4, 0);
            vy0 = dpbusds_sse2(vy0, vx, loadu_si128(w32, 0));
            vy4 = dpbusds_sse2(vy4, vx, loadu_si128(w32, 16));
        }
        let vout0 = _mm_mul_ps(_mm_cvtepi32_ps(vy0), loadu_ps(scale8, 0));
        let vout4 = _mm_mul_ps(_mm_cvtepi32_ps(vy4), loadu_ps(scale8, 4));
        storeu_ps(out8, 0, vout0);
        storeu_ps(out8, 4, vout4);
    }
}

/// Multiplies a dense int8 matrix, stored in 8x4 blocks, with a vector, with SSE4.1.
// Upstream C: dnn/vec_avx.h:cgemv8x4 (SSSE3 path)
#[target_feature(enable = "sse4.1")]
pub(super) fn cgemv8x4_sse4_1(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    let mut x = [0u8; MAX_INPUTS];
    for (xi, &v) in x.iter_mut().zip(&_x[..cols]) {
        *xi = quantize_to_u8(v);
    }

    let xq = &x[..cols];
    let mut w = w;
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let (wrow, rest) = w.split_at(8 * cols);
        w = rest;
        let mut vy0 = _mm_setzero_si128();
        let mut vy4 = _mm_setzero_si128();
        for (x4, w32) in xq.chunks_exact(4).zip(wrow.chunks_exact(32)) {
            let vx = set1_u8x4(x4, 0);
            vy0 = dpbusds_ssse3(vy0, vx, loadu_si128(w32, 0));
            vy4 = dpbusds_ssse3(vy4, vx, loadu_si128(w32, 16));
        }
        let vout0 = _mm_mul_ps(_mm_cvtepi32_ps(vy0), loadu_ps(scale8, 0));
        let vout4 = _mm_mul_ps(_mm_cvtepi32_ps(vy4), loadu_ps(scale8, 4));
        storeu_ps(out8, 0, vout0);
        storeu_ps(out8, 4, vout4);
    }
}

// =========================================================================
// Sparse int8 GEMV
// =========================================================================

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, with AVX2 and FMA.
// Upstream C: dnn/vec_avx.h:sparse_cgemv8x4 (AVX2 path)
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn sparse_cgemv8x4_avx2(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    // The 4 spare bytes let a position masked to MAX_INPUTS - 1 read 4 bytes in bounds. The
    // SparseIndex keeps every position below cols, so the mask never changes one.
    let mut x = [0u8; MAX_INPUTS + 4];
    vector_ps_to_u8(&mut x, _x, cols);
    let at = |pos: i32| pos as usize & (MAX_INPUTS - 1);

    let (mut idx, mut w) = (idx, w);

    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut vy0 = _mm256_setzero_si256();
        let ids4 = ids.chunks_exact(4);
        let ws = wg.chunks_exact(128);
        let (idr, wr) = (ids4.remainder(), ws.remainder());
        for (p, w128) in ids4.zip(ws) {
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(&x, at(p[0])), loadu_si256(w128, 0));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(&x, at(p[1])), loadu_si256(w128, 32));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(&x, at(p[2])), loadu_si256(w128, 64));
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(&x, at(p[3])), loadu_si256(w128, 96));
        }
        for (&pos, w32) in idr.iter().zip(wr.chunks_exact(32)) {
            vy0 = dpbusds_avx2(vy0, broadcast_u8x4(&x, at(pos)), loadu_si256(w32, 0));
        }
        let vout = _mm256_cvtepi32_ps(vy0);
        storeu_ps256(out8, 0, _mm256_mul_ps(vout, loadu_ps256(scale8, 0)));
    }
}

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, with SSE2.
// Upstream C: dnn/vec_avx.h:sparse_cgemv8x4 (SSE2 path)
#[target_feature(enable = "sse2")]
pub(super) fn sparse_cgemv8x4_sse2(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    // The 4 spare bytes let a position masked to MAX_INPUTS - 1 read 4 bytes in bounds. The
    // SparseIndex keeps every position below cols, so the mask never changes one.
    let mut x = [0u8; MAX_INPUTS + 4];
    for (xi, &v) in x.iter_mut().zip(&_x[..cols]) {
        *xi = quantize_to_u8(v);
    }
    let at = |pos: i32| pos as usize & (MAX_INPUTS - 1);

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut vy0 = _mm_setzero_si128();
        let mut vy4 = _mm_setzero_si128();
        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let vx = set1_u8x4(&x, at(pos));
            vy0 = dpbusds_sse2(vy0, vx, loadu_si128(w32, 0));
            vy4 = dpbusds_sse2(vy4, vx, loadu_si128(w32, 16));
        }
        let vout0 = _mm_mul_ps(_mm_cvtepi32_ps(vy0), loadu_ps(scale8, 0));
        let vout4 = _mm_mul_ps(_mm_cvtepi32_ps(vy4), loadu_ps(scale8, 4));
        storeu_ps(out8, 0, vout0);
        storeu_ps(out8, 4, vout4);
    }
}

/// Multiplies an 8x4 block-sparse int8 matrix with a vector, with SSE4.1.
// Upstream C: dnn/vec_avx.h:sparse_cgemv8x4 (SSSE3 path)
#[target_feature(enable = "sse4.1")]
pub(super) fn sparse_cgemv8x4_sse4_1(
    out: &mut [f32],
    w: &[i8],
    idx: &[i32],
    scale: &[f32],
    rows: usize,
    cols: usize,
    _x: &[f32],
) {
    const MAX_INPUTS: usize = 2048;
    // The 4 spare bytes let a position masked to MAX_INPUTS - 1 read 4 bytes in bounds. The
    // SparseIndex keeps every position below cols, so the mask never changes one.
    let mut x = [0u8; MAX_INPUTS + 4];
    for (xi, &v) in x.iter_mut().zip(&_x[..cols]) {
        *xi = quantize_to_u8(v);
    }
    let at = |pos: i32| pos as usize & (MAX_INPUTS - 1);

    let (mut idx, mut w) = (idx, w);
    for (out8, scale8) in out[..rows].chunks_exact_mut(8).zip(scale.chunks_exact(8)) {
        let Some((&colblocks, rest)) = idx.split_first() else {
            break;
        };
        let (ids, rest) = rest.split_at(colblocks as usize);
        let (wg, wrest) = w.split_at(32 * colblocks as usize);
        (idx, w) = (rest, wrest);
        let mut vy0 = _mm_setzero_si128();
        let mut vy4 = _mm_setzero_si128();
        for (&pos, w32) in ids.iter().zip(wg.chunks_exact(32)) {
            let vx = set1_u8x4(&x, at(pos));
            vy0 = dpbusds_ssse3(vy0, vx, loadu_si128(w32, 0));
            vy4 = dpbusds_ssse3(vy4, vx, loadu_si128(w32, 16));
        }
        let vout0 = _mm_mul_ps(_mm_cvtepi32_ps(vy0), loadu_ps(scale8, 0));
        let vout4 = _mm_mul_ps(_mm_cvtepi32_ps(vy4), loadu_ps(scale8, 4));
        storeu_ps(out8, 0, vout0);
        storeu_ps(out8, 4, vout4);
    }
}

/// Runs the scalar addition, compiled for AVX2.
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn add_assign_avx2(out: &mut [f32], x: &[f32]) {
    add_assign_scalar(out, x);
}

/// Runs the scalar convolution with 3x3 kernels, compiled for AVX2.
#[cfg(feature = "deep-plc")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) fn conv2d_3x3_avx2(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
) {
    conv2d_3x3_scalar(
        out,
        weights,
        in_channels,
        out_channels,
        input,
        height,
        hstride,
    );
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::dnn::kernels::{sgemv_scalar, sparse_sgemv8x4_scalar};

    #[test]
    fn sgemv_sse2_matches_scalar_reference() {
        if !std::arch::is_x86_feature_detected!("sse2") {
            return;
        }

        let rows = 12usize;
        let cols = 7usize;
        let col_stride = rows;
        let weights: Vec<f32> = (0..(cols * col_stride))
            .map(|i| ((i as i32 % 11) - 5) as f32 * 0.03125)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as i32 % 7) - 3) as f32 * 0.0625)
            .collect();

        let mut out_scalar = vec![0.0f32; rows];
        sgemv_scalar(&mut out_scalar, &weights, rows, cols, col_stride, &x);

        let mut out_sse2 = vec![0.0f32; rows];
        // SAFETY: the test returned early unless runtime detection found SSE2.
        unsafe {
            sgemv_sse2(&mut out_sse2, &weights, rows, cols, col_stride, &x);
        }

        assert_eq!(out_sse2, out_scalar);
    }

    #[test]
    fn sparse_sgemv8x4_sse2_matches_scalar_reference() {
        if !std::arch::is_x86_feature_detected!("sse2") {
            return;
        }

        let rows = 8usize;
        let x_len = 12usize;
        let idx: Vec<i32> = vec![2, 0, 4];
        let w: Vec<f32> = (0..64).map(|i| ((i % 13) - 6) as f32 * 0.015625).collect();
        let x: Vec<f32> = (0..x_len)
            .map(|i| ((i as i32 % 9) - 4) as f32 * 0.09375)
            .collect();

        let mut out_scalar = vec![0.0f32; rows];
        sparse_sgemv8x4_scalar(&mut out_scalar, &w, &idx, rows, &x);

        let mut out_sse2 = vec![0.0f32; rows];
        // SAFETY: the test returned early unless runtime detection found SSE2.
        unsafe {
            sparse_sgemv8x4_sse2(&mut out_sse2, &w, &idx, rows, &x);
        }

        assert_eq!(out_sse2, out_scalar);
    }
}
