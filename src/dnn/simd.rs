//! SIMD-accelerated DNN vector primitives.
//!
//! This module provides SIMD dispatch for performance-critical DNN functions.
//! On x86/x86_64, the arch tier selects the AVX2+FMA, SSE4.1 or SSE2 path, as
//! C's RTCD tables do. On aarch64, NEON is always available and selected at
//! compile time, and the arch tier selects the int8 kernels with DOTPROD. On
//! 32-bit ARM, runtime detection selects NEON, and the kernels need the feature
//! `nightly`. On other architectures (or with the `simd` feature disabled),
//! falls through to scalar.
//!
//! Each kernel matches the C kernel of its tier bit for bit. A fused
//! multiply-add therefore stands exactly where C has one, and the results of
//! two tiers can differ, as they do in C.

#![allow(
    unsafe_code,
    reason = "calls target-feature kernels, and vector loads and stores take raw pointers"
)]

use crate::{
    arch::Arch,
    dnn::kernels::{MAX_INT8_COLS, SparseIndex},
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
))]
mod neon;

/// Returns whether the target or the CPU has NEON, the condition for the NEON kernels.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
))]
#[inline]
fn has_neon_kernels(arch: Arch) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = arch;
        true
    }
    #[cfg(target_arch = "arm")]
    arch.has_neon()
}

/// Returns whether the target or the CPU has SSE2, the condition for the SSE2 kernels.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_sse2_kernels(arch: Arch) -> bool {
    // Upstream compiles its generic DNN code against `vec_avx.h` whenever `__SSE2__` is
    // defined, so its tiers below SSE2 run the SSE2 arithmetic on such targets.
    cfg!(target_feature = "sse2") || arch.has_sse2()
}

/// Returns whether the target or the CPU has SSE4.1, the condition for the SSE4.1 int8 kernels.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_sse4_1_kernels(arch: Arch) -> bool {
    // Upstream's generic DNN code saturates pair sums whenever `__SSSE3__` is defined, and
    // compilers for x86_64 Macs define it.
    cfg!(target_feature = "sse4.1") || arch.has_sse4_1()
}

// -- Dispatch functions --
// Each function selects the best available SIMD implementation at runtime,
// falling back to the scalar version.

/// Dispatches [`super::kernels::sgemv_scalar`] to the best kernel for the arch tier.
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
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::sgemv_neon(out, weights, rows, cols, col_stride, x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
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

    super::kernels::sgemv_scalar(out, weights, rows, cols, col_stride, x);
}

/// Dispatches [`super::kernels::sparse_sgemv8x4_scalar`] to the best kernel for the arch tier.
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
        unsafe { neon::sparse_sgemv8x4_neon(out, w, idx, rows, x) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if _arch.has_avx2() {
                // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
                // runtime detection found them, because other crates cannot construct a SIMD tier
                // of `Arch`.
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

        super::kernels::sparse_sgemv8x4_scalar(out, w, idx, rows, x);
    }
}

/// Dispatches [`super::kernels::cgemv8x4_scalar`] to the best kernel for the arch tier.
///
/// The kernels for x86 quantize to `u8`, so the caller adds `subias` instead of
/// `bias`.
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
    if _arch.has_dotprod() {
        // SAFETY: `_arch.has_dotprod()` holds only when runtime detection found DOTPROD, because
        // other crates cannot construct a SIMD tier of `Arch`.
        unsafe { aarch64::cgemv8x4_dotprod(out, w, scale, rows, cols, x) };
        return;
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::cgemv8x4_neon(out, w, scale, rows, cols, x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe { x86::cgemv8x4_avx2(out, w, scale, rows, cols, x) };
            return;
        }
        if has_sse4_1_kernels(_arch) {
            // SAFETY: `has_sse4_1_kernels` holds only when the target enables SSE4.1 or runtime detection
            // found it, because other crates cannot construct a SIMD tier of `Arch`.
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
        super::kernels::cgemv8x4_scalar_su(out, w, scale, rows, cols, x);
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    super::kernels::cgemv8x4_scalar(out, w, scale, rows, cols, x);
}

/// Dispatches [`super::kernels::sparse_cgemv8x4_scalar`] to the best kernel for the arch tier.
///
/// The kernels for x86 quantize to `u8`, so the caller adds `subias` instead of
/// `bias`.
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
    if _arch.has_dotprod() {
        // SAFETY: `_arch.has_dotprod()` holds only when runtime detection found DOTPROD, because
        // other crates cannot construct a SIMD tier of `Arch`.
        unsafe { aarch64::sparse_cgemv8x4_dotprod(out, w, idx, scale, rows, cols, x) };
        return;
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::sparse_cgemv8x4_neon(out, w, idx, scale, rows, cols, x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe { x86::sparse_cgemv8x4_avx2(out, w, idx, scale, rows, cols, x) };
            return;
        }
        if has_sse4_1_kernels(_arch) {
            // SAFETY: `has_sse4_1_kernels` holds only when the target enables SSE4.1 or runtime detection
            // found it, because other crates cannot construct a SIMD tier of `Arch`.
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
        super::kernels::sparse_cgemv8x4_scalar_su(out, w, idx, scale, rows, cols, x);
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    super::kernels::sparse_cgemv8x4_scalar(out, w, idx, scale, rows, cols, x);
}

/// Dispatches [`super::kernels::vec_tanh_scalar`] to the best kernel for the arch tier.
#[inline]
pub(crate) fn vec_tanh(x: &mut [f32], _arch: Arch) {
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::vec_tanh_neon(x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe { x86::vec_tanh_avx2(x) };
            return;
        }
        if has_sse2_kernels(_arch) {
            // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
            // found it, because other crates cannot construct a SIMD tier of `Arch`.
            unsafe { x86::vec_tanh_sse2(x) };
            return;
        }
    }

    super::kernels::vec_tanh_scalar(x);
}

/// Dispatches [`super::kernels::vec_sigmoid_scalar`] to the best kernel for the arch tier.
#[inline]
pub(crate) fn vec_sigmoid(x: &mut [f32], _arch: Arch) {
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::vec_sigmoid_neon(x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe { x86::vec_sigmoid_avx2(x) };
            return;
        }
        if has_sse2_kernels(_arch) {
            // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
            // found it, because other crates cannot construct a SIMD tier of `Arch`.
            unsafe { x86::vec_sigmoid_sse2(x) };
            return;
        }
    }

    super::kernels::vec_sigmoid_scalar(x);
}

/// Returns `true` when the active int8 GEMV path uses unsigned u8 quantization.
///
/// On x86, int8 GEMV uses unsigned input quantization and the `subias`
/// correction path at all arch tiers.
///
/// On aarch64 NEON (signed i8) and non-x86 scalar fallback, regular `bias` is
/// used.
// Upstream C: dnn/vec_avx.h:USE_SU_BIAS
#[inline]
#[must_use]
pub(crate) fn has_su_kernels(arch: Arch) -> bool {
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

/// Dispatches [`super::kernels::softmax_scalar`] to the best kernel for the arch tier.
#[inline]
pub(crate) fn softmax(x: &mut [f32], _arch: Arch) {
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if has_neon_kernels(_arch) {
        // SAFETY: the function needs NEON. This code compiles only for aarch64 targets that enable
        // it and for 32-bit ARM, where `has_neon_kernels` holds only when detection found it. Other
        // crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        unsafe { neon::softmax_neon(x) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if _arch.has_avx2() {
            // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or
            // runtime detection found them, because other crates cannot construct a SIMD tier of
            // `Arch`.
            unsafe { x86::softmax_avx2(x) };
            return;
        }
        // C's SSE4.1 build computes the SSE2 exponential.
        if has_sse2_kernels(_arch) {
            // SAFETY: `has_sse2_kernels` holds only when the target enables SSE2 or runtime detection
            // found it, because other crates cannot construct a SIMD tier of `Arch`.
            unsafe { x86::softmax_sse2(x) };
            return;
        }
    }

    super::kernels::softmax_scalar(x);
}

/// Adds `x` to `out`.
#[inline]
pub(crate) fn add_assign(out: &mut [f32], x: &[f32], _arch: Arch) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if _arch.has_avx2() {
        // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        unsafe { x86::add_assign_avx2(out, x) };
        return;
    }

    super::kernels::add_assign_scalar(out, x);
}

/// Convolves `input` with 3x3 kernels.
#[cfg(feature = "deep-plc")]
#[inline]
pub(crate) fn conv2d_3x3(
    out: &mut [f32],
    weights: &[f32],
    in_channels: usize,
    out_channels: usize,
    input: &[f32],
    height: usize,
    hstride: usize,
    _arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if _arch.has_avx2() {
        // SAFETY: `_arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        unsafe {
            x86::conv2d_3x3_avx2(
                out,
                weights,
                in_channels,
                out_channels,
                input,
                height,
                hstride,
            );
        }
        return;
    }

    super::kernels::conv2d_3x3_scalar(
        out,
        weights,
        in_channels,
        out_channels,
        input,
        height,
        hstride,
    );
}
