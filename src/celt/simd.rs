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
/// On aarch64, the C reference only uses NEON for `pitch_xcorr`, not for
/// the standalone `xcorr_kernel` (called from celt_lpc). The NEON version does
/// NOT accumulate into `sum` (starts from zero), while the scalar version does.
/// To match C behavior, we use scalar on aarch64 for this function.
///
/// Upstream C: celt/pitch.h:xcorr_kernel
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

/// SIMD-accelerated inner products.
/// Dispatches to SSE on x86 or NEON on aarch64, with scalar fallback.
#[inline(always)]
#[must_use]
pub(crate) fn inner_prods<const N: usize>(
    pairs: [(&[f32], &[f32]); N],
    n: usize,
    arch: Arch,
) -> [f32; N] {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected.
        return unsafe { aarch64::inner_prods_neon(pairs, n) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when runtime detection found SSE, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::inner_prods_sse(pairs, n) };
    }

    let _ = arch;
    super::pitch::inner_prods_scalar(pairs, n)
}

/// SIMD-accelerated pitch cross-correlation.
/// Dispatches to AVX2 on x86 or NEON on aarch64, with scalar fallback.
///
/// Below AVX2, upstream x86 RTCD runs `pitch_xcorr_sse` with the SSE kernels.
///
/// Upstream C: celt/pitch.h:celt_pitch_xcorr
#[inline(always)]
pub(crate) fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected.
        unsafe { aarch64::pitch_xcorr_neon(x, y, xcorr, len) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when runtime detection found AVX2 and FMA, because
        // other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::pitch_xcorr_avx2(x, y, xcorr, len) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        return pitch_xcorr_sse(x, y, xcorr, len, arch);
    }

    let _ = arch;
    super::pitch::pitch_xcorr_scalar(x, y, xcorr, len);
}

/// Computes the pitch cross-correlation with the dispatched kernels.
///
/// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn pitch_xcorr_sse(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    let max_pitch = xcorr.len();
    let mut i = 0;
    while i + 3 < max_pitch {
        let mut sum = [0.0f32; 4];
        xcorr_kernel(&x[..len], &y[i..], &mut sum, len, arch);
        xcorr[i..i + 4].copy_from_slice(&sum);
        i += 4;
    }
    while i < max_pitch {
        [xcorr[i]] = inner_prods([(x, &y[i..])], len, arch);
        i += 1;
    }
}

/// SIMD-accelerated constant-coefficient comb filter.
/// Dispatches to SSE on x86, with scalar fallback.
///
/// Upstream C: celt/pitch.h:comb_filter_const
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
    super::comb_filter::comb_filter_const_scalar(y, y_start, x, x_start, t, n, g10, g11, g12);
}

/// SIMD-accelerated constant-coefficient in-place comb filter.
/// Dispatches to SSE on x86, with scalar fallback.
///
/// Upstream C: celt/pitch.h:comb_filter_const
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
    super::comb_filter::comb_filter_const_inplace_scalar(buf, start, t, n, g10, g11, g12);
}

/// SIMD-accelerated conversion of samples to 16 bits.
/// Dispatches to SSE2 on x86 or NEON on aarch64, with scalar fallback.
///
/// Upstream C: celt/mathops.h:celt_float2int16
#[inline(always)]
pub(crate) fn float2int16_slice(input: &[f32], output: &mut [i16], arch: Arch) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: every aarch64 target includes NEON, and `arch.has_neon()` confirms the NEON tier
        // was selected.
        return unsafe { aarch64::float2int16_slice_neon(input, output) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::float2int16_slice_sse2(input, output) };
    }

    let _ = arch;
    super::float_cast::float2int16_slice_scalar(input, output);
}

/// Runs the PVQ search in caller-provided scratch.
///
/// The SSE2 search pads its arrays to `n + 3` values, so it handles every `n`, as C does.
///
/// Upstream C: celt/vq.h:op_pvq_search
#[inline(always)]
pub(crate) fn pvq_search(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    n: i32,
    arch: Arch,
    scratch: &mut [f32],
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        let len = (n as usize).saturating_add(3);
        if len > super::vq::PVQ_SCRATCH_LEN {
            // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
            // crates cannot construct a SIMD tier of `Arch`.
            return unsafe { x86::pvq_search_sse2_large(x, iy, k, n) };
        }
        let (x_copy, rest) = scratch.split_at_mut(len);
        let (y, signy) = rest.split_at_mut(len);
        // SAFETY: `arch.has_sse2()` holds only when runtime detection found SSE2, because other
        // crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::pvq_search_sse2(x, iy, k, n, x_copy, y, &mut signy[..len]) };
    }

    let _ = arch;
    super::vq::pvq_search_scalar(x, iy, k, n, scratch)
}
