//! SIMD dispatch for performance-critical CELT functions.
//!
//! On x86 and x86_64, [`Arch`] selects the kernels for SSE, SSE2 and AVX2. On
//! aarch64, and on 32-bit ARM with the `nightly` feature, it selects those for
//! NEON. The scalar code runs everywhere else.

#![allow(
    unsafe_code,
    reason = "calls target-feature kernels, and vector loads and stores take raw pointers"
)]

use num_complex::Complex;

use crate::{
    arch::Arch,
    celt::{fft::FftState, math::Peaks},
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64;

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "v7", feature = "nightly")
))]
pub(crate) mod neon;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32;

// -- Dispatch functions --
// Each function dispatches based on the `arch` parameter, which was detected
// once at encoder/decoder init via `select_arch()`.

/// Runs the cross-correlation kernel with SSE on x86, and the scalar one elsewhere.
///
/// On aarch64, C uses the NEON kernel only inside of [`pitch_xcorr`]. That
/// kernel overwrites `sum`, and the callers of this function need it to add.
// Upstream C: celt/pitch.h:xcorr_kernel
#[inline(always)]
pub(crate) fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize, arch: Arch) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when the target includes SSE or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::xcorr_kernel_sse(x, y, sum, len) };
    }

    let _ = arch;
    super::pitch::xcorr_kernel_scalar(x, y, sum, len);
}

/// Returns inner products, with SSE on x86, NEON on ARM, and the scalar code elsewhere.
#[inline(always)]
#[must_use]
pub(crate) fn inner_prods<const N: usize>(
    pairs: [(&[f32], &[f32]); N],
    n: usize,
    arch: Arch,
) -> [f32; N] {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when the target
        // includes it or detection found it. Other crates cannot construct a NEON tier of `Arch`,
        // and `Arch::capped` never raises one. Detection returns it if the target includes NEON,
        // and on 32-bit ARM also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later
        // have it, so `v7` holds too.
        return unsafe { neon::inner_prods_neon(pairs, n) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when the target includes SSE or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::inner_prods_sse(pairs, n) };
    }

    let _ = arch;
    super::pitch::inner_prods_scalar(pairs, n)
}

/// Computes the rotations and the FFT of the inverse MDCT, with NEON on aarch64.
///
/// The scalar code runs elsewhere.
// Upstream C: celt/mdct.h:clt_mdct_backward
#[inline(always)]
pub(crate) fn inverse_mdct(
    st: &FftState<'_>,
    input: &[f32],
    stride: usize,
    trig: &[f32],
    out: &mut [Complex<f32>],
    arch: Arch,
) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: `arch.has_neon()` holds only when the target includes NEON, because detection
        // finds it only then and other crates cannot construct a NEON tier of `Arch`.
        return unsafe { aarch64::mdct::inverse_mdct_neon(st, input, stride, trig, out) };
    }

    let _ = arch;
    super::mdct::inverse_mdct_scalar(st, input, stride, trig, out);
}

/// Computes the correlations of `x` and `y`, with AVX2 on x86, and NEON on ARM.
///
/// Below AVX2, x86 runs the scalar loop with the SSE kernels, as C does.
// Upstream C: celt/pitch.h:celt_pitch_xcorr
#[inline(always)]
pub(crate) fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if arch.has_neon() {
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when the target
        // includes it or detection found it. Other crates cannot construct a NEON tier of `Arch`,
        // and `Arch::capped` never raises one. Detection returns it if the target includes NEON,
        // and on 32-bit ARM also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later
        // have it, so `v7` holds too.
        unsafe { neon::pitch_xcorr_neon(x, y, xcorr, len) };
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_avx2() {
        // SAFETY: `arch.has_avx2()` holds only when the target includes AVX2 and FMA or runtime
        // detection found them, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::pitch_xcorr_avx2(x, y, xcorr, len) };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        return pitch_xcorr_sse(x, y, xcorr, len, arch);
    }

    let _ = arch;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    wasm32::pitch_xcorr_simd128(x, y, xcorr, len);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    super::pitch::pitch_xcorr_scalar(x, y, xcorr, len);
}

/// Computes the pitch cross-correlation with the dispatched kernels.
// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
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

/// Filters `x` with constant gains into `y`, with SSE on x86, and NEON on aarch64.
// Upstream C: celt/pitch.h:comb_filter_const
#[inline(always)]
pub fn comb_filter_const(
    y: &mut [f32],
    x: &[f32],
    x_start: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
    arch: Arch,
) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: `arch.has_neon()` holds only when the target includes NEON, because detection
        // finds it only then and other crates cannot construct a NEON tier of `Arch`.
        return unsafe {
            aarch64::postfilter::comb_filter_const_neon(y, x, x_start, t, [g10, g11, g12]);
        };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when the target includes SSE or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::comb_filter_const_sse(y, x, x_start, t, g10, g11, g12) };
    }

    let _ = arch;
    super::comb_filter::comb_filter_const_scalar(y, x, x_start, t, g10, g11, g12);
}

/// Filters in place with constant gains, with SSE on x86, and NEON on aarch64.
// Upstream C: celt/pitch.h:comb_filter_const
#[inline(always)]
pub fn comb_filter_const_inplace(
    buf: &mut [f32],
    start: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
    arch: Arch,
) {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: `arch.has_neon()` holds only when the target includes NEON, because detection
        // finds it only then and other crates cannot construct a NEON tier of `Arch`.
        return unsafe {
            aarch64::postfilter::comb_filter_const_inplace_neon(buf, start, t, [g10, g11, g12]);
        };
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse() {
        // SAFETY: `arch.has_sse()` holds only when the target includes SSE or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::comb_filter_const_inplace_sse(buf, start, t, g10, g11, g12) };
    }

    let _ = arch;
    super::comb_filter::comb_filter_const_inplace_scalar(buf, start, t, g10, g11, g12);
}

/// Runs the de-emphasis on a single channel, with NEON on aarch64.
///
/// It returns the filter state after the last sample.
// Upstream C: celt/pitch.h:celt_deemphasis
#[inline(always)]
#[must_use]
pub(crate) fn deemphasis_mono(x: &[f32], y: &mut [f32], coef0: f32, m: f32, arch: Arch) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if arch.has_neon() {
        // SAFETY: `arch.has_neon()` holds only when the target includes NEON, because detection
        // finds it only then and other crates cannot construct a NEON tier of `Arch`.
        return unsafe { aarch64::postfilter::deemphasis_mono_neon(x, y, coef0, m) };
    }

    let _ = arch;
    super::decoder::deemphasis_mono_scalar(x, y, coef0, m)
}

/// Runs the de-emphasis on two channels with interleaved output, with NEON on aarch64.
///
/// With the `qext` feature, it only runs the scalar code.
// Upstream C: celt/pitch.h:deemphasis_stereo_simple
#[inline(always)]
pub(crate) fn deemphasis_stereo(
    ch0: &[f32],
    ch1: &[f32],
    pcm: &mut [f32],
    coef0: f32,
    mem: &mut [f32; 2],
    arch: Arch,
) {
    // C built with QEXT has the scalar loop only. The custom decoder passes `Arch::Scalar` for the
    // scalar loop, also where `has_neon` is always true.
    #[cfg(all(target_arch = "aarch64", not(feature = "qext")))]
    if arch != Arch::Scalar {
        // SAFETY: a tier above `Arch::Scalar` exists only when the target includes NEON, because
        // detection finds it only then and other crates cannot construct one.
        return unsafe {
            aarch64::postfilter::deemphasis_stereo_neon(ch0, ch1, pcm, coef0, mem);
        };
    }

    let _ = arch;
    super::decoder::deemphasis_stereo_scalar(ch0, ch1, pcm, coef0, mem);
}

/// Converts samples to 16 bits, with SSE2 on x86, NEON on ARM, and `simd128` on WebAssembly.
// Upstream C: celt/mathops.h:celt_float2int16
#[inline(always)]
pub(crate) fn float2int16_slice(input: &[f32], output: &mut [i16], arch: Arch) {
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", target_feature = "v7", feature = "nightly")
    ))]
    if arch.has_neon() {
        let (blocks, tail) = input.as_chunks::<16>();
        let (out_blocks, out_tail) = output.as_chunks_mut::<16>();
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when the target
        // includes it or detection found it. Other crates cannot construct a NEON tier of `Arch`,
        // and `Arch::capped` never raises one. Detection returns it if the target includes NEON,
        // and on 32-bit ARM also if Linux reports NEON for this CPU. Only CPUs with ARMv7 or later
        // have it, so `v7` holds too.
        unsafe { neon::float2int16_blocks_neon(blocks, out_blocks) };
        super::float_cast::float2int16_slice_scalar(tail, out_tail);
        return;
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        // SAFETY: `arch.has_sse2()` holds only when the target includes SSE2 or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::float2int16_slice_sse2(input, output) };
    }

    let _ = arch;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (input, output) = {
        let (blocks, tail) = input.as_chunks::<8>();
        let (out_blocks, out_tail) = output.as_chunks_mut::<8>();
        wasm32::float2int16_blocks_simd128(blocks, out_blocks);
        (tail, out_tail)
    };
    super::float_cast::float2int16_slice_scalar(input, output);
}

/// Limits samples to `[-2, 2]`, and searches them for peaks first, with NEON on 32-bit ARM.
// Upstream C: celt/mathops.h:opus_limit2_checkwithin1
#[inline(always)]
pub(crate) fn limit_and_find_peaks(samples: &mut [f32], arch: Arch) -> Peaks {
    #[cfg(all(target_arch = "arm", target_feature = "v7", feature = "nightly"))]
    if arch.has_neon() {
        let (blocks, tail) = samples.as_chunks_mut::<16>();
        // SAFETY: the function needs NEON, and `arch.has_neon()` holds only when detection found it.
        // Other crates cannot construct a NEON tier of `Arch`, and `Arch::capped` never raises one.
        // Detection returns it if the target includes NEON or if Linux reports NEON for this CPU.
        // Only CPUs with ARMv7 or later have it, so `v7` holds too.
        if let Some(peaks) = unsafe { neon::limit_blocks_and_find_peaks_neon(blocks) } {
            return match super::math::limit_and_find_peaks_scalar(tail) {
                Peaks::Absent => peaks,
                Peaks::Found => Peaks::Found,
            };
        }
    }

    let _ = arch;
    super::math::limit_and_find_peaks_scalar(samples)
}

/// Runs the PVQ search in caller-provided scratch, with SSE2 on x86.
///
/// The SSE2 search pads its arrays to `n + 3` values, so it handles every `n`, as C does.
// Upstream C: celt/vq.h:op_pvq_search
#[inline(always)]
pub(crate) fn pvq_search(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    arch: Arch,
    scratch: &mut [f32],
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if arch.has_sse2() {
        let len = x.len().saturating_add(3);
        if len > super::vq::PVQ_SCRATCH_LEN {
            // SAFETY: `arch.has_sse2()` holds only when the target includes SSE2 or runtime
            // detection found it, because other crates cannot construct a SIMD tier of `Arch`.
            return unsafe { x86::pvq_search_sse2_large(x, iy, k) };
        }
        let (x_copy, rest) = scratch.split_at_mut(len);
        let (y, signy) = rest.split_at_mut(len);
        // SAFETY: `arch.has_sse2()` holds only when the target includes SSE2 or runtime detection
        // found it, because other crates cannot construct a SIMD tier of `Arch`.
        return unsafe { x86::pvq_search_sse2(x, iy, k, x_copy, y, &mut signy[..len]) };
    }

    let _ = arch;
    super::vq::pvq_search_scalar(x, iy, k, scratch)
}
