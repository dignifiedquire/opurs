//! SIMD-accelerated DNN vector primitives.
//!
//! This module provides SIMD dispatch for performance-critical DNN functions.
//! On x86/x86_64, the arch tier selects the AVX2+FMA, SSE4.1 or SSE2 path, as C's RTCD tables do.
//! On aarch64, NEON is always available and selected at compile time.
//! On other architectures (or with the `simd` feature disabled), falls through to scalar.
//!
//! Unlike CELT/SILK (which require bit-exactness), DNN inference is approximate,
//! so FMA instructions are used freely.

#![allow(
    unsafe_code,
    reason = "calls target-feature kernels, and vector loads and stores take raw pointers"
)]

use crate::{
    arch::Arch,
    dnn::vec::{MAX_INT8_COLS, SparseIndex},
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;

/// Returns whether the target or the CPU has SSE2, the condition for the SSE2 kernels.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_sse2_kernels(arch: Arch) -> bool {
    // Upstream compiles its generic DNN code against `vec_avx.h` whenever `__SSE2__` is
    // defined, so its tiers below SSE2 run the SSE2 arithmetic on such targets.
    cfg!(target_feature = "sse2") || arch.has_sse2()
}

// -- Dispatch functions --
// Each function selects the best available SIMD implementation at runtime,
// falling back to the scalar version.

/// SIMD-accelerated dense float matrix-vector multiply.
#[inline]
pub(crate) fn sgemv(
    out: &mut [f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
    _arch: Arch,
) {
    // The kernels take each of the cols columns as col_stride weights, read the first rows of
    // them and x[..cols], and write out[..rows].
    assert!(out.len() >= rows && x.len() >= cols && col_stride >= rows);
    assert!(
        cols.checked_mul(col_stride)
            .is_some_and(|n| n <= weights.len())
    );
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::sgemv_neon(out, weights, rows, cols, col_stride, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sgemv_avx2(out, weights, rows, cols, col_stride, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sgemv_sse2(out, weights, rows, cols, col_stride, x) };
                return;
            }
        }

        super::vec::sgemv_scalar(out, weights, rows, cols, col_stride, x);
    }
}

/// SIMD-accelerated sparse float matrix-vector multiply (8x4 block sparse).
#[inline]
pub(crate) fn sparse_sgemv8x4(
    out: &mut [f32],
    w: &[f32],
    idx: &SparseIndex,
    x: &[f32],
    _arch: Arch,
) {
    // The kernels write 8 outputs per group, read 32 weights per block and read x at the
    // positions the index lists.
    let rows = idx.rows();
    assert!(out.len() >= rows && x.len() >= idx.cols());
    assert!(idx.blocks().checked_mul(32).is_some_and(|n| n <= w.len()));
    let idx = idx.as_slice();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::sparse_sgemv8x4_neon(out, w, idx, rows, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sparse_sgemv8x4_avx2(out, w, idx, rows, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sparse_sgemv8x4_sse2(out, w, idx, rows, x) };
                return;
            }
        }

        super::vec::sparse_sgemv8x4_scalar(out, w, idx, rows, x);
    }
}

/// SIMD-accelerated dense int8 matrix-vector multiply (8x4 blocking).
#[inline]
pub(crate) fn cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    _arch: Arch,
) {
    // The kernels handle 8 rows and 4 columns at a time, quantize x[..cols] into a
    // MAX_INT8_COLS-sized buffer, read rows * cols weights and write out[..rows].
    assert!(rows.is_multiple_of(8) && cols.is_multiple_of(4) && cols <= MAX_INT8_COLS);
    assert!(x.len() >= cols && out.len() >= rows && scale.len() >= rows);
    assert!(rows.checked_mul(cols).is_some_and(|n| n <= w.len()));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if _arch.has_dotprod() {
            // SAFETY: `_arch.has_dotprod()` holds only when runtime detection found DOTPROD, because
            // other crates cannot construct a SIMD tier of `Arch`.
            unsafe { aarch64::cgemv8x4_dotprod(out, w, scale, rows, cols, x) };
        } else {
            // SAFETY: this code compiles only for targets that enable NEON.
            unsafe { aarch64::cgemv8x4_neon(out, w, scale, rows, cols, x) };
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::cgemv8x4_avx2(out, w, scale, rows, cols, x) };
                return;
            }
            if _arch.has_sse4_1() {
                // SAFETY: `_arch.has_sse4_1()` holds only when runtime detection found SSE4.1, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::cgemv8x4_sse4_1(out, w, scale, rows, cols, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::cgemv8x4_sse2(out, w, scale, rows, cols, x) };
                return;
            }
            // C runs its SSE2 kernel at this tier too. This computes the same sums without SSE2.
            super::vec::cgemv8x4_scalar_su(out, w, scale, rows, cols, x);
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        super::vec::cgemv8x4_scalar(out, w, scale, rows, cols, x);
    }
}

/// SIMD-accelerated sparse int8 matrix-vector multiply (8x4 block sparse).
#[inline]
pub(crate) fn sparse_cgemv8x4(
    out: &mut [f32],
    w: &[i8],
    idx: &SparseIndex,
    scale: &[f32],
    x: &[f32],
    _arch: Arch,
) {
    // The kernels quantize x[..cols] into a MAX_INT8_COLS-sized buffer, read 32 weights per
    // block and write 8 outputs per group.
    let (rows, cols) = (idx.rows(), idx.cols());
    assert!(cols <= MAX_INT8_COLS && x.len() >= cols);
    assert!(out.len() >= rows && scale.len() >= rows);
    assert!(idx.blocks().checked_mul(32).is_some_and(|n| n <= w.len()));
    let idx = idx.as_slice();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if _arch.has_dotprod() {
            // SAFETY: `_arch.has_dotprod()` holds only when runtime detection found DOTPROD, because
            // other crates cannot construct a SIMD tier of `Arch`.
            unsafe { aarch64::sparse_cgemv8x4_dotprod(out, w, idx, scale, rows, cols, x) };
        } else {
            // SAFETY: this code compiles only for targets that enable NEON.
            unsafe { aarch64::sparse_cgemv8x4_neon(out, w, idx, scale, rows, cols, x) };
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sparse_cgemv8x4_avx2(out, w, idx, scale, rows, cols, x) };
                return;
            }
            if _arch.has_sse4_1() {
                // SAFETY: `_arch.has_sse4_1()` holds only when runtime detection found SSE4.1, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sparse_cgemv8x4_sse4_1(out, w, idx, scale, rows, cols, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::sparse_cgemv8x4_sse2(out, w, idx, scale, rows, cols, x) };
                return;
            }
            // C runs its SSE2 kernel at this tier too. This computes the same sums without SSE2.
            super::vec::sparse_cgemv8x4_scalar_su(out, w, idx, scale, rows, cols, x);
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        super::vec::sparse_cgemv8x4_scalar(out, w, idx, scale, rows, cols, x);
    }
}

// =========================================================================
// Scalar activation functions (dispatch to NEON/AVX on supported platforms)
// =========================================================================
// On aarch64, C's vec_neon.h redefines the scalar activation functions to
// broadcast into a NEON register, call the 4-wide version, and extract lane 0.
// This gives slightly different results due to FMA and approximate reciprocal.

/// Scalar tanh approximation, matching platform-specific behavior.
///
/// On aarch64: broadcasts into NEON, calls tanh4_approx, extracts lane 0.
/// On x86 with AVX2: broadcasts into __m256, calls tanh8_approx, extracts lane 0.
/// This matches C's `vec_avx.h:tanh_approx` which uses `_mm256_rcp_ps` (approximate
/// reciprocal) rather than true division, producing slightly different results.
#[inline]
pub fn tanh_approx(x: f32, _arch: Arch) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::tanh_approx_neon(x) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::tanh_approx_avx2(x) };
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::tanh_approx_sse2(x) };
            }
        }

        super::vec::tanh_approx(x)
    }
}

/// Scalar sigmoid approximation, matching platform-specific behavior.
///
/// On aarch64: broadcasts into NEON, calls sigmoid4_approx, extracts lane 0.
/// On x86 with AVX2: broadcasts into __m256, calls sigmoid8_approx, extracts lane 0.
#[inline]
pub(crate) fn sigmoid_approx(x: f32, _arch: Arch) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::sigmoid_approx_neon(x) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::sigmoid_approx_avx2(x) };
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::sigmoid_approx_sse2(x) };
            }
        }

        super::vec::sigmoid_approx(x)
    }
}

/// Scalar lpcnet_exp, matching platform-specific behavior.
///
/// On aarch64: broadcasts into NEON, calls exp4_approx, extracts lane 0.
/// On x86 with AVX2: broadcasts into __m256, calls exp8_approx, extracts lane 0.
#[inline]
pub(crate) fn lpcnet_exp(x: f32, _arch: Arch) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::lpcnet_exp_neon(x) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::lpcnet_exp_avx2(x) };
            }
            // C's SSE4.1 build computes the SSE2 exponential.
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                return unsafe { x86::lpcnet_exp_sse2(x) };
            }
        }

        super::vec::lpcnet_exp(x)
    }
}

/// SIMD-accelerated batch tanh approximation.
#[inline]
pub(crate) fn vec_tanh(y: &mut [f32], x: &[f32], _arch: Arch) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::vec_tanh_neon(y, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::vec_tanh_avx2(y, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::vec_tanh_sse2(y, x) };
                return;
            }
        }

        super::vec::vec_tanh_scalar(y, x);
    }
}

/// SIMD-accelerated batch sigmoid approximation.
#[inline]
pub(crate) fn vec_sigmoid(y: &mut [f32], x: &[f32], _arch: Arch) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::vec_sigmoid_neon(y, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::vec_sigmoid_avx2(y, x) };
                return;
            }
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::vec_sigmoid_sse2(y, x) };
                return;
            }
        }

        super::vec::vec_sigmoid_scalar(y, x);
    }
}

/// Returns `true` when the active int8 GEMV path uses unsigned u8 quantization.
///
/// On x86, upstream C defines `USE_SU_BIAS` for both AVX2 and SSE2/SSE4.1
/// variants in `vec_avx.h`, so int8 GEMV uses unsigned input quantization and
/// the `subias` correction path.
///
/// On aarch64 NEON (signed i8) and non-x86 scalar fallback, regular `bias` is
/// used.
///
/// Upstream C: dnn/vec_avx.h:USE_SU_BIAS
#[inline]
pub(crate) fn use_su_bias(arch: Arch) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = arch;
        false // NEON uses signed i8 quantization
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let _ = arch;
        true // x86 build uses vec_avx.h (USE_SU_BIAS) for all arch tiers
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = arch;
        false // scalar fallback uses signed i8
    }
}

/// SIMD-accelerated batch softmax (unnormalized exp).
#[inline]
pub(crate) fn softmax(y: &mut [f32], x: &[f32], _arch: Arch) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: this code compiles only for targets that enable NEON.
        unsafe { aarch64::softmax_neon(y, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because other
                // crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::softmax_avx2(y, x) };
                return;
            }
            // C's SSE4.1 build computes the SSE2 exponential.
            if has_sse2_kernels(_arch) {
                // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
                // found it, because other crates cannot construct a SIMD tier of `Arch`.
                unsafe { x86::softmax_sse2(y, x) };
                return;
            }
        }

        super::vec::softmax_scalar(y, x);
    }
}
