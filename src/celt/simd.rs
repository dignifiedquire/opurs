//! SIMD-accelerated CELT functions.
//!
//! This module provides SIMD dispatch for performance-critical CELT functions.
//! On x86/x86_64, the `Arch` enum selects SSE/SSE2/SSE4.1/AVX2 paths.
//! On aarch64, NEON is selected when arch indicates it.
//! On other architectures (or with the `simd` feature disabled), falls through to scalar.

#![allow(
    unsafe_code,
    reason = "calls target-feature kernels, and vector loads and stores take raw pointers"
)]

use crate::arch::Arch;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64;

// -- Dispatch functions --
// Each function dispatches based on the `arch` parameter, which was detected
// once at encoder/decoder init via `opus_select_arch()`.

/// SIMD-accelerated 4-way cross-correlation kernel.
/// Dispatches to SSE on x86 (arch >= SSE), with scalar fallback.
///
/// On aarch64, the C reference only uses NEON for `celt_pitch_xcorr`, not for
/// the standalone `xcorr_kernel` (called from celt_lpc). The NEON version does
/// NOT accumulate into `sum` (starts from zero), while the scalar version does.
/// To match C behavior, we use scalar on aarch64 for this function.
#[inline(always)]
pub(crate) fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize, arch: Arch) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::xcorr_kernel_sse(x, y, sum, len) };
    }

    let _ = arch;
    super::pitch::xcorr_kernel_scalar(x, y, sum, len);
}

/// SIMD-accelerated inner product.
/// Dispatches to SSE on x86 or NEON on aarch64, with scalar fallback.
#[inline(always)]
pub(crate) fn celt_inner_prod(x: &[f32], y: &[f32], n: usize, arch: Arch) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected. The kernel checks that x and y hold n values.
        return unsafe { aarch64::celt_inner_prod_neon(x, y, n) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::celt_inner_prod_sse(x, y, n) };
    }

    let _ = arch;
    super::pitch::celt_inner_prod_scalar(x, y, n)
}

/// SIMD-accelerated dual inner product.
/// Dispatches to SSE on x86 or NEON on aarch64, with scalar fallback.
#[inline(always)]
pub(crate) fn dual_inner_prod(
    x: &[f32],
    y01: &[f32],
    y02: &[f32],
    n: usize,
    arch: Arch,
) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected. The kernel checks that x, y01 and y02 hold n values.
        return unsafe { aarch64::dual_inner_prod_neon(x, y01, y02, n) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::dual_inner_prod_sse(x, y01, y02, n) };
    }

    let _ = arch;
    super::pitch::dual_inner_prod_scalar(x, y01, y02, n)
}

/// SIMD-accelerated pitch cross-correlation.
/// Dispatches to AVX2 on x86 or NEON on aarch64, with scalar fallback.
///
/// Below AVX2, upstream x86 RTCD runs `celt_pitch_xcorr_c` with the SSE kernels.
#[inline(always)]
pub(crate) fn celt_pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected.
        unsafe { aarch64::celt_pitch_xcorr_neon(x, y, xcorr, len) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because
        // other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::celt_pitch_xcorr_avx2(x, y, xcorr, len) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        return celt_pitch_xcorr_c(x, y, xcorr, len, arch);
    }

    let _ = arch;
    super::pitch::celt_pitch_xcorr_scalar(x, y, xcorr, len);
}

/// Computes the pitch cross-correlation with the dispatched kernels.
///
/// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn celt_pitch_xcorr_c(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    let max_pitch = xcorr.len();
    let mut i = 0;
    while i + 3 < max_pitch {
        let mut sum = [0.0f32; 4];
        xcorr_kernel(&x[..len], &y[i..], &mut sum, len, arch);
        xcorr[i..i + 4].copy_from_slice(&sum);
        i += 4;
    }
    while i < max_pitch {
        xcorr[i] = celt_inner_prod(x, &y[i..], len, arch);
        i += 1;
    }
}

/// SIMD-accelerated constant-coefficient comb filter.
/// Dispatches to SSE on x86, with scalar fallback.
#[inline(always)]
pub fn comb_filter_const(
    y: &mut [f32],
    y_start: usize,
    x: &[f32],
    x_start: usize,
    t: i32,
    n: i32,
    g10: f32,
    g11: f32,
    g12: f32,
    arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::comb_filter_const_sse(y, y_start, x, x_start, t, n, g10, g11, g12) };
    }

    let _ = arch;
    super::common::comb_filter_const_c(y, y_start, x, x_start, t, n, g10, g11, g12);
}

/// SIMD-accelerated constant-coefficient in-place comb filter.
/// Dispatches to SSE on x86, with scalar fallback.
#[inline(always)]
pub fn comb_filter_const_inplace(
    buf: &mut [f32],
    start: usize,
    t: i32,
    n: i32,
    g10: f32,
    g11: f32,
    g12: f32,
    arch: Arch,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::comb_filter_const_inplace_sse(buf, start, t, n, g10, g11, g12) };
    }

    let _ = arch;
    let t_usize = t as usize;
    let n_usize = n as usize;
    let mut x4 = buf[start - t_usize - 2];
    let mut x3 = buf[start - t_usize - 1];
    let mut x2 = buf[start - t_usize];
    let mut x1 = buf[start - t_usize + 1];
    for i in 0..n_usize {
        let x0 = buf[start + i - t_usize + 2];
        buf[start + i] = buf[start + i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// SIMD-accelerated conversion of samples to 16 bits.
/// Dispatches to SSE2 on x86 or NEON on aarch64, with scalar fallback.
#[inline(always)]
pub fn celt_float2int16(input: &[f32], output: &mut [i16], arch: Arch) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected.
        return unsafe { aarch64::celt_float2int16_neon(input, output) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::celt_float2int16_sse2(input, output) };
    }

    let _ = arch;
    super::float_cast::celt_float2int16_scalar(input, output);
}

/// SIMD-accelerated PVQ search.
/// Dispatches to SSE2 on x86, with scalar fallback.
/// The SSE2 version handles any N by zero-padding arrays to N+3 elements,
/// matching C which always uses SSE2 at arch >= 2 regardless of alignment.
#[inline(always)]
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn op_pvq_search(x: &mut [f32], iy: &mut [i32], k: i32, n: i32, arch: Arch) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::op_pvq_search_sse2(x, iy, k, n) };
    }

    let _ = arch;
    super::vq::op_pvq_search_c(x, iy, k, n, arch)
}

/// Runs `op_pvq_search` in caller-provided scratch.
#[inline(always)]
pub(crate) fn op_pvq_search_in(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    n: i32,
    arch: Arch,
    scratch: &mut super::vq::PvqSearchScratch,
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        let len = (n as usize).saturating_add(3);
        if len > super::vq::PVQ_SCRATCH_LEN {
            // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
            // crates cannot construct a SIMD tier of `Arch`.
            return unsafe { x86::op_pvq_search_sse2(x, iy, k, n) };
        }
        // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe {
            x86::op_pvq_search_sse2_in(
                x,
                iy,
                k,
                n,
                &mut scratch.x[..len],
                &mut scratch.y[..len],
                &mut scratch.signy[..len],
            )
        };
    }

    let _ = arch;
    super::vq::op_pvq_search_c_in(x, iy, k, n, scratch)
}
