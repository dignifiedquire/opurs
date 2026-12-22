//! x86/x86_64 SIMD implementations for CELT functions.
//!
//! SSE, SSE2, SSE4.1, and AVX2 intrinsics for pitch analysis and related functions.
//! All functions require `#[target_feature]` and are called only after runtime feature detection.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::celt::float_cast::{CELT_SIG_SCALE, celt_float2int16_scalar};

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "sse")]
#[inline]
fn loadu_ps(v: &[f32], i: usize) -> __m128 {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the unaligned load reads.
    unsafe { _mm_loadu_ps(v.as_ptr()) }
}

/// Loads `v[i..i + 4]`.
#[target_feature(enable = "sse2")]
#[inline]
fn loadu_si128(v: &[i32], i: usize) -> __m128i {
    let v = &v[i..i + 4];
    // SAFETY: `v` holds the 4 integers the unaligned load reads.
    unsafe { _mm_loadu_si128(v.as_ptr() as *const __m128i) }
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "sse2")]
#[inline]
fn storeu_si128(v: &mut [i32], i: usize, a: __m128i) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 integers the unaligned store writes.
    unsafe { _mm_storeu_si128(v.as_mut_ptr() as *mut __m128i, a) }
}

/// Loads `v[i..i + 8]`.
#[target_feature(enable = "avx")]
#[inline]
fn loadu_ps256(v: &[f32], i: usize) -> __m256 {
    let v = &v[i..i + 8];
    // SAFETY: `v` holds the 8 floats the unaligned load reads.
    unsafe { _mm256_loadu_ps(v.as_ptr()) }
}

/// Loads the first `n < 8` values of `v[i..]` into the low lanes and zeroes the rest.
#[target_feature(enable = "avx2")]
#[inline]
fn maskload_ps256(v: &[f32], i: usize, n: usize) -> __m256 {
    const MASK_TABLE: [i32; 15] = [-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    let mask = &MASK_TABLE[7 - n..15 - n];
    let v = &v[i..i + n];
    // SAFETY: `mask` holds the 8 lanes the mask load reads. The masked load reads only the
    // lanes whose mask is set, which are the first `n` and lie in `v`.
    unsafe {
        let m = _mm256_loadu_si256(mask.as_ptr() as *const __m256i);
        _mm256_maskload_ps(v.as_ptr(), m)
    }
}

/// Stores `a` into `v[i..i + 8]`.
#[target_feature(enable = "avx")]
#[inline]
fn storeu_ps256(v: &mut [f32], i: usize, a: __m256) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 floats the unaligned store writes.
    unsafe { _mm256_storeu_ps(v.as_mut_ptr(), a) }
}

/// Stores `a` into `v[i..i + 4]`.
#[target_feature(enable = "sse")]
#[inline]
fn storeu_ps(v: &mut [f32], i: usize, a: __m128) {
    let v = &mut v[i..i + 4];
    // SAFETY: `v` holds the 4 floats the unaligned store writes.
    unsafe { _mm_storeu_ps(v.as_mut_ptr(), a) }
}

/// Stores `a` into `v[i..i + 8]`.
#[target_feature(enable = "sse2")]
#[inline]
fn storeu_epi16(v: &mut [i16], i: usize, a: __m128i) {
    let v = &mut v[i..i + 8];
    // SAFETY: `v` holds the 8 integers the unaligned store writes.
    unsafe { _mm_storeu_si128(v.as_mut_ptr() as *mut __m128i, a) }
}

/// SSE implementation of `xcorr_kernel`.
/// Port of `celt/x86/pitch_sse.c:xcorr_kernel_sse`.
#[target_feature(enable = "sse")]
pub(crate) fn xcorr_kernel_sse(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    debug_assert!(len >= 3);
    // The loads below reach x[len - 1] and y[len + 2].
    assert!(x.len() >= len && y.len() >= len + 3);

    let mut xsum1 = loadu_ps(sum, 0);
    let mut xsum2 = _mm_setzero_ps();

    // Each step reads x[j..j + 4] and the 7 values y[j..j + 7] its two loads cover.
    let xs = x[..len].chunks_exact(4);
    let mut j = len - xs.remainder().len();
    for (x4, y7) in xs.zip(y.windows(7).step_by(4)) {
        let x0 = loadu_ps(x4, 0);
        let yj = loadu_ps(y7, 0);
        let y3 = loadu_ps(y7, 3);

        // sum[0..4] += x[j+0] * y[j+0..j+3]
        xsum1 = _mm_add_ps(xsum1, _mm_mul_ps(_mm_shuffle_ps(x0, x0, 0x00), yj));
        // sum[0..4] += x[j+1] * y[j+1..j+4]
        xsum2 = _mm_add_ps(
            xsum2,
            _mm_mul_ps(_mm_shuffle_ps(x0, x0, 0x55), _mm_shuffle_ps(yj, y3, 0x49)),
        );
        // sum[0..4] += x[j+2] * y[j+2..j+5]
        xsum1 = _mm_add_ps(
            xsum1,
            _mm_mul_ps(_mm_shuffle_ps(x0, x0, 0xaa), _mm_shuffle_ps(yj, y3, 0x9e)),
        );
        // sum[0..4] += x[j+3] * y[j+3..j+6]
        xsum2 = _mm_add_ps(xsum2, _mm_mul_ps(_mm_shuffle_ps(x0, x0, 0xff), y3));
    }

    // Handle remaining 1-3 elements.
    // Must match C accumulation order exactly: alternate xsum1/xsum2
    // for each remaining element, then combine at the end.
    if j < len {
        xsum1 = _mm_add_ps(xsum1, _mm_mul_ps(_mm_set1_ps(x[j]), loadu_ps(y, j)));
        j += 1;
        if j < len {
            xsum2 = _mm_add_ps(xsum2, _mm_mul_ps(_mm_set1_ps(x[j]), loadu_ps(y, j)));
            j += 1;
            if j < len {
                xsum1 = _mm_add_ps(xsum1, _mm_mul_ps(_mm_set1_ps(x[j]), loadu_ps(y, j)));
            }
        }
    }

    storeu_ps(sum, 0, _mm_add_ps(xsum1, xsum2));
}

/// AVX2+FMA implementation of 8-wide `xcorr_kernel`.
/// Port of `celt/x86/pitch_avx.c:xcorr_kernel_avx`.
/// Computes 8 cross-correlation results simultaneously using 256-bit vectors.
/// Uses FMA (`_mm256_fmadd_ps`) to match C reference exactly.
#[target_feature(enable = "avx2", enable = "fma")]
fn xcorr_kernel_avx2(x: &[f32], y: &[f32], sum: &mut [f32; 8], len: usize) {
    // The loads below reach x[len - 1] and y[len + 6].
    assert!(x.len() >= len && y.len() >= len + 7);

    let mut xsum0 = _mm256_setzero_ps();
    let mut xsum1 = _mm256_setzero_ps();
    let mut xsum2 = _mm256_setzero_ps();
    let mut xsum3 = _mm256_setzero_ps();
    let mut xsum4 = _mm256_setzero_ps();
    let mut xsum5 = _mm256_setzero_ps();
    let mut xsum6 = _mm256_setzero_ps();
    let mut xsum7 = _mm256_setzero_ps();

    // Each step reads x[i..i + 8] and the 15 values y[i..i + 15] its 8 shifted loads cover.
    let xs = x[..len].chunks_exact(8);
    let i = len - xs.remainder().len();
    for (x8, y15) in xs.zip(y.windows(15).step_by(8)) {
        let x0 = loadu_ps256(x8, 0);
        xsum0 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 0), xsum0);
        xsum1 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 1), xsum1);
        xsum2 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 2), xsum2);
        xsum3 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 3), xsum3);
        xsum4 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 4), xsum4);
        xsum5 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 5), xsum5);
        xsum6 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 6), xsum6);
        xsum7 = _mm256_fmadd_ps(x0, loadu_ps256(y15, 7), xsum7);
    }

    // Handle remaining 1-7 elements with masked loads.
    // This matches upstream `celt/x86/pitch_avx.c` exactly.
    if i < len {
        let n = len - i;
        let x0 = maskload_ps256(x, i, n);
        xsum0 = _mm256_fmadd_ps(x0, maskload_ps256(y, i, n), xsum0);
        xsum1 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 1, n), xsum1);
        xsum2 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 2, n), xsum2);
        xsum3 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 3, n), xsum3);
        xsum4 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 4, n), xsum4);
        xsum5 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 5, n), xsum5);
        xsum6 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 6, n), xsum6);
        xsum7 = _mm256_fmadd_ps(x0, maskload_ps256(y, i + 7, n), xsum7);
    }

    // 8 horizontal sums
    // Compute [0 4] [1 5] [2 6] [3 7] by combining 128-bit halves
    xsum0 = _mm256_add_ps(
        _mm256_permute2f128_ps(xsum0, xsum4, 2 << 4),
        _mm256_permute2f128_ps(xsum0, xsum4, 1 | (3 << 4)),
    );
    xsum1 = _mm256_add_ps(
        _mm256_permute2f128_ps(xsum1, xsum5, 2 << 4),
        _mm256_permute2f128_ps(xsum1, xsum5, 1 | (3 << 4)),
    );
    xsum2 = _mm256_add_ps(
        _mm256_permute2f128_ps(xsum2, xsum6, 2 << 4),
        _mm256_permute2f128_ps(xsum2, xsum6, 1 | (3 << 4)),
    );
    xsum3 = _mm256_add_ps(
        _mm256_permute2f128_ps(xsum3, xsum7, 2 << 4),
        _mm256_permute2f128_ps(xsum3, xsum7, 1 | (3 << 4)),
    );
    // Compute [0 1 4 5] [2 3 6 7]
    xsum0 = _mm256_hadd_ps(xsum0, xsum1);
    xsum1 = _mm256_hadd_ps(xsum2, xsum3);
    // Compute [0 1 2 3 4 5 6 7]
    xsum0 = _mm256_hadd_ps(xsum0, xsum1);
    storeu_ps256(sum, 0, xsum0);
}

/// AVX2 implementation of `celt_pitch_xcorr`.
/// Processes 8 correlations at a time using `xcorr_kernel_avx2`.
/// Tail uses scalar `celt_inner_prod` (dispatched to SSE via RTCD), matching C.
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) fn celt_pitch_xcorr_avx2(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
    let max_pitch = xcorr.len();
    debug_assert!(max_pitch > 0);
    debug_assert!(x.len() >= len);

    let mut i = 0usize;
    while i + 7 < max_pitch {
        let mut sum = [0.0f32; 8];
        xcorr_kernel_avx2(&x[..len], &y[i..], &mut sum, len);
        xcorr[i] = sum[0];
        xcorr[i + 1] = sum[1];
        xcorr[i + 2] = sum[2];
        xcorr[i + 3] = sum[3];
        xcorr[i + 4] = sum[4];
        xcorr[i + 5] = sum[5];
        xcorr[i + 6] = sum[6];
        xcorr[i + 7] = sum[7];
        i += 8;
    }
    // Handle remaining 1-7 with SSE celt_inner_prod, matching C's
    // `celt_inner_prod(_x, _y+i, len, arch)` which dispatches to SSE.
    while i < max_pitch {
        xcorr[i] = celt_inner_prod_sse(x, &y[i..], len);
        i += 1;
    }
}

/// SSE implementation of `celt_inner_prod`.
/// Port of `celt/x86/pitch_sse.c:celt_inner_prod_sse`.
#[target_feature(enable = "sse")]
pub(crate) fn celt_inner_prod_sse(x: &[f32], y: &[f32], n: usize) -> f32 {
    let (x, y) = (&x[..n], &y[..n]);
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);

    let mut sum = _mm_setzero_ps();
    for (xc, yc) in xs.by_ref().zip(ys.by_ref()) {
        sum = _mm_add_ps(sum, _mm_mul_ps(loadu_ps(xc, 0), loadu_ps(yc, 0)));
    }

    // Horizontal sum: sum all 4 lanes
    let hi = _mm_movehl_ps(sum, sum);
    sum = _mm_add_ps(sum, hi);
    let hi2 = _mm_shuffle_ps(sum, sum, 0x55);
    sum = _mm_add_ss(sum, hi2);

    let mut result: f32 = _mm_cvtss_f32(sum);

    // Handle remaining elements
    for (a, b) in xs.remainder().iter().zip(ys.remainder()) {
        result += a * b;
    }

    result
}

/// SSE implementation of `dual_inner_prod`.
/// Port of `celt/x86/pitch_sse.c:dual_inner_prod_sse`.
#[target_feature(enable = "sse")]
pub(crate) fn dual_inner_prod_sse(x: &[f32], y01: &[f32], y02: &[f32], n: usize) -> (f32, f32) {
    let (x, y01, y02) = (&x[..n], &y01[..n], &y02[..n]);
    let mut xs = x.chunks_exact(4);
    let mut y1s = y01.chunks_exact(4);
    let mut y2s = y02.chunks_exact(4);

    let mut sum1 = _mm_setzero_ps();
    let mut sum2 = _mm_setzero_ps();
    for ((xc, y1c), y2c) in xs.by_ref().zip(y1s.by_ref()).zip(y2s.by_ref()) {
        let xv = loadu_ps(xc, 0);
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(xv, loadu_ps(y1c, 0)));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(xv, loadu_ps(y2c, 0)));
    }

    // Horizontal sum for sum1
    let hi1 = _mm_movehl_ps(sum1, sum1);
    sum1 = _mm_add_ps(sum1, hi1);
    let hi1b = _mm_shuffle_ps(sum1, sum1, 0x55);
    sum1 = _mm_add_ss(sum1, hi1b);
    let mut xy01 = _mm_cvtss_f32(sum1);

    // Horizontal sum for sum2
    let hi2 = _mm_movehl_ps(sum2, sum2);
    sum2 = _mm_add_ps(sum2, hi2);
    let hi2b = _mm_shuffle_ps(sum2, sum2, 0x55);
    sum2 = _mm_add_ss(sum2, hi2b);
    let mut xy02 = _mm_cvtss_f32(sum2);

    // Handle remaining elements
    for ((xi, y1), y2) in xs
        .remainder()
        .iter()
        .zip(y1s.remainder())
        .zip(y2s.remainder())
    {
        xy01 += xi * y1;
        xy02 += xi * y2;
    }

    (xy01, xy02)
}

/// SSE2 implementation of `op_pvq_search`.
/// Port of `celt/x86/vq_sse2.c:op_pvq_search_sse2`.
///
/// Uses `_mm_rsqrt_ps` for approximate reciprocal sqrt in the greedy pulse search,
/// which may produce slightly different results from scalar (this matches C behavior).
#[target_feature(enable = "sse2")]
pub(crate) fn op_pvq_search_sse2(x_in: &mut [f32], iy: &mut [i32], k: i32, n_i32: i32) -> f32 {
    // Standard CELT bands hold at most 176 coefficients. The scratch is padded to N+3 for SIMD
    // overread and sentinel values, as upstream's ALLOCs are.
    const STACK_LEN: usize = 176 + 3;
    assert!(n_i32 >= 0);
    let len = n_i32 as usize + 3;
    if len <= STACK_LEN {
        let mut x = [0.0f32; STACK_LEN];
        let mut y = [0.0f32; STACK_LEN];
        let mut signy = [0.0f32; STACK_LEN];
        op_pvq_search_sse2_in(
            x_in,
            iy,
            k,
            n_i32,
            &mut x[..len],
            &mut y[..len],
            &mut signy[..len],
        )
    } else {
        let mut x = vec![0.0f32; len];
        let mut y = vec![0.0f32; len];
        let mut signy = vec![0.0f32; len];
        op_pvq_search_sse2_in(x_in, iy, k, n_i32, &mut x, &mut y, &mut signy)
    }
}

/// Runs `op_pvq_search_sse2` in caller-provided scratch of N+3 values each.
#[target_feature(enable = "sse2")]
pub(crate) fn op_pvq_search_sse2_in(
    x_in: &mut [f32],
    iy: &mut [i32],
    k: i32,
    n_i32: i32,
    x: &mut [f32],
    y: &mut [f32],
    signy: &mut [f32],
) -> f32 {
    assert!(n_i32 >= 0);
    let n = n_i32 as usize;
    // The 4-wide loops below reach index round_up(n, 4) - 1 of each buffer, and the sentinels
    // fill x[n + 2] and y[n + 2].
    assert!(x.len() >= n + 3 && y.len() >= n + 3 && signy.len() >= n + 3);
    assert!(iy.len() >= (n + 3) & !3);
    // The 4-wide loops run over round_up(n, 4) values of each buffer.
    let m = (n + 3) & !3;

    x[..n].copy_from_slice(&x_in[..n]);
    x[n] = 0.0;
    x[n + 1] = 0.0;
    x[n + 2] = 0.0;

    let signmask = _mm_set_ps1(-0.0f32);
    let fours = _mm_set_epi32(4, 4, 4, 4);

    // Initialize: compute |X|, save signs, clear y and iy
    let mut sums = _mm_setzero_ps();
    let chunks = x[..m]
        .chunks_exact_mut(4)
        .zip(y[..m].chunks_exact_mut(4))
        .zip(iy[..m].chunks_exact_mut(4))
        .zip(signy[..m].chunks_exact_mut(4));
    for (((xc, yc), iyc), sc) in chunks {
        let x4 = loadu_ps(xc, 0);
        let s4 = _mm_cmplt_ps(x4, _mm_setzero_ps());
        // Get rid of the sign
        let x4 = _mm_andnot_ps(signmask, x4);
        sums = _mm_add_ps(sums, x4);
        storeu_ps(yc, 0, _mm_setzero_ps());
        storeu_si128(iyc, 0, _mm_setzero_si128());
        storeu_ps(xc, 0, x4);
        storeu_ps(sc, 0, s4);
    }

    // Horizontal sum of sums
    sums = _mm_add_ps(sums, _mm_shuffle_ps(sums, sums, 0x4E));
    sums = _mm_add_ps(sums, _mm_shuffle_ps(sums, sums, 0xB1));

    let mut xy: f32 = 0.0;
    let mut yy: f32 = 0.0;
    let mut pulses_left = k;

    // Pre-search by projecting on the pyramid
    if k > (n_i32 >> 1) {
        let mut sum = _mm_cvtss_f32(sums);
        let epsilon = 1e-15f32;
        if !(sum > epsilon && sum < 64.0) {
            x[0] = 1.0;
            for xj in x[1..n].iter_mut() {
                *xj = 0.0;
            }
            sums = _mm_set_ps1(1.0);
            sum = 1.0;
            let _ = sum;
        }
        let rcp4 = _mm_mul_ps(_mm_set_ps1((k as f32) + 0.8), _mm_rcp_ps(sums));
        let mut xy4 = _mm_setzero_ps();
        let mut yy4 = _mm_setzero_ps();
        let mut pulses_sum = _mm_setzero_si128();

        let chunks = x[..m]
            .chunks_exact(4)
            .zip(iy[..m].chunks_exact_mut(4))
            .zip(y[..m].chunks_exact_mut(4));
        for ((xc, iyc), yc) in chunks {
            let x4 = loadu_ps(xc, 0);
            let rx4 = _mm_mul_ps(x4, rcp4);
            let iy4 = _mm_cvttps_epi32(rx4);
            pulses_sum = _mm_add_epi32(pulses_sum, iy4);
            storeu_si128(iyc, 0, iy4);
            let y4 = _mm_cvtepi32_ps(iy4);
            xy4 = _mm_add_ps(xy4, _mm_mul_ps(x4, y4));
            yy4 = _mm_add_ps(yy4, _mm_mul_ps(y4, y4));
            // Double y[] so we don't have to do it in the search loop
            storeu_ps(yc, 0, _mm_add_ps(y4, y4));
        }

        // Horizontal sum of pulses
        pulses_sum = _mm_add_epi32(pulses_sum, _mm_shuffle_epi32(pulses_sum, 0x4E));
        pulses_sum = _mm_add_epi32(pulses_sum, _mm_shuffle_epi32(pulses_sum, 0xB1));
        pulses_left -= _mm_cvtsi128_si32(pulses_sum);

        // Horizontal sum of xy
        xy4 = _mm_add_ps(xy4, _mm_shuffle_ps(xy4, xy4, 0x4E));
        xy4 = _mm_add_ps(xy4, _mm_shuffle_ps(xy4, xy4, 0xB1));
        xy = _mm_cvtss_f32(xy4);

        // Horizontal sum of yy
        yy4 = _mm_add_ps(yy4, _mm_shuffle_ps(yy4, yy4, 0x4E));
        yy4 = _mm_add_ps(yy4, _mm_shuffle_ps(yy4, yy4, 0xB1));
        yy = _mm_cvtss_f32(yy4);
    }

    // Sentinel values prevent SIMD overread from affecting results
    x[n] = -100.0;
    x[n + 1] = -100.0;
    x[n + 2] = -100.0;
    y[n] = 100.0;
    y[n + 1] = 100.0;
    y[n + 2] = 100.0;

    // Fill first bin with excess pulses (should never happen, but safety)
    if pulses_left > n_i32 + 3 {
        let tmp = pulses_left as f32;
        yy += tmp * tmp;
        yy += tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    // Greedy per-pulse search
    for _i in 0..pulses_left {
        yy += 1.0;
        let xy4 = _mm_set1_ps(xy);
        let yy4 = _mm_set1_ps(yy);
        let mut max = _mm_setzero_ps();
        let mut pos = _mm_setzero_si128();
        let mut count = _mm_set_epi32(3, 2, 1, 0);

        for (xc, yc) in x[..m].chunks_exact(4).zip(y[..m].chunks_exact(4)) {
            let x4 = _mm_add_ps(loadu_ps(xc, 0), xy4);
            let y4 = loadu_ps(yc, 0);
            let y4 = _mm_add_ps(y4, yy4);
            let y4 = _mm_rsqrt_ps(y4);
            let r4 = _mm_mul_ps(x4, y4);
            // Update index of max
            pos = _mm_max_epi16(
                pos,
                _mm_and_si128(count, _mm_castps_si128(_mm_cmpgt_ps(r4, max))),
            );
            // Update max
            max = _mm_max_ps(max, r4);
            count = _mm_add_epi32(count, fours);
        }

        // Horizontal max
        let mut max2 = _mm_max_ps(max, _mm_shuffle_ps(max, max, 0x4E));
        max2 = _mm_max_ps(max2, _mm_shuffle_ps(max2, max2, 0xB1));
        // Find which lane(s) match the global max
        pos = _mm_and_si128(pos, _mm_castps_si128(_mm_cmpeq_ps(max, max2)));
        pos = _mm_max_epi16(pos, _mm_unpackhi_epi64(pos, pos));
        pos = _mm_max_epi16(pos, _mm_shufflelo_epi16(pos, 0x4E));
        let best_id = _mm_cvtsi128_si32(pos) as usize;

        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    // Restore original signs
    for (iyc, sc) in iy[..m].chunks_exact_mut(4).zip(signy[..m].chunks_exact(4)) {
        let y4 = loadu_si128(iyc, 0);
        let s4 = _mm_castps_si128(loadu_ps(sc, 0));
        let y4 = _mm_xor_si128(_mm_add_epi32(y4, s4), s4);
        storeu_si128(iyc, 0, y4);
    }

    yy
}

/// SSE implementation of `comb_filter_const`.
/// Port of `celt/x86/pitch_sse.c:comb_filter_const_sse`.
///
/// Processes 4 samples at a time using shuffles to slide the pitch-tap window.
/// The C version takes raw pointers with negative indexing; here we use explicit
/// offsets into the buffer slices.
#[target_feature(enable = "sse")]
pub(crate) fn comb_filter_const_sse(
    y: &mut [f32],
    y_start: usize,
    x: &[f32],
    x_start: usize,
    t_i32: i32,
    n_i32: i32,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    // The loads below reach from x[x_start - t - 2] to x[x_start + n - 1], and the stores reach
    // y[y_start + n - 1].
    assert!(t_i32 >= 2 && n_i32 >= 0);
    let t = t_i32 as usize;
    let n = n_i32 as usize;
    assert!(x_start >= t + 2 && x_start + n <= x.len() && y_start + n <= y.len());
    let g10v = _mm_set1_ps(g10);
    let g11v = _mm_set1_ps(g11);
    let g12v = _mm_set1_ps(g12);

    // x0v = x[x_start - T - 2 .. x_start - T + 2] (the initial 4-sample window)
    let mut x0v = loadu_ps(x, x_start - t - 2);

    // Each step reads x[x_start + i..][..4] and the delayed x[x_start + i - t + 2..][..4], and
    // writes y[y_start + i..][..4], for i < n rounded down to 4.
    let n4 = n & !3;
    let current = x[x_start..x_start + n4].chunks_exact(4);
    let delayed = x[x_start - t + 2..x_start - t + 2 + n4].chunks_exact(4);
    let out = y[y_start..y_start + n4].chunks_exact_mut(4);
    for ((xc, dc), yc) in current.zip(delayed).zip(out) {
        let yi = loadu_ps(xc, 0);
        let x4v = loadu_ps(dc, 0);

        // Construct shifted windows using shuffles (matches C #else path)
        let x2v = _mm_shuffle_ps(x0v, x4v, 0x4e); // [x0[2],x0[3],x4[0],x4[1]]
        let x1v = _mm_shuffle_ps(x0v, x2v, 0x99); // [x0[1],x0[2],x2[1],x2[2]] => offset+1
        let x3v = _mm_shuffle_ps(x2v, x4v, 0x99); // [x2[1],x2[2],x4[1],x4[2]] => offset+3

        // yi += g10*x2 + (g11*(x3+x1) + g12*(x4+x0))
        let yi = _mm_add_ps(yi, _mm_mul_ps(g10v, x2v));
        let yi2 = _mm_add_ps(
            _mm_mul_ps(g11v, _mm_add_ps(x3v, x1v)),
            _mm_mul_ps(g12v, _mm_add_ps(x4v, x0v)),
        );
        let yi = _mm_add_ps(yi, yi2);

        x0v = x4v;
        storeu_ps(yc, 0, yi);
    }

    // Intentionally no scalar tail: upstream SSE path only processes i < N-3.
    // Tail handling exists in C only under CUSTOM_MODES.
}

/// SSE implementation of in-place `comb_filter_const`.
#[target_feature(enable = "sse")]
pub(crate) fn comb_filter_const_inplace_sse(
    buf: &mut [f32],
    start: usize,
    t_i32: i32,
    n_i32: i32,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    debug_assert!(t_i32 >= 15);

    // The loads below reach from buf[start - t - 2] to buf[start + n - 1].
    assert!(t_i32 >= 2 && n_i32 >= 0);
    let t = t_i32 as usize;
    let n = n_i32 as usize;
    assert!(start >= t + 2 && start + n <= buf.len());
    let g10v = _mm_set1_ps(g10);
    let g11v = _mm_set1_ps(g11);
    let g12v = _mm_set1_ps(g12);

    // x0v = buf[start - T - 2 .. start - T + 2]
    let mut x0v = loadu_ps(buf, start - t - 2);

    let mut i = 0usize;
    while i + 3 < n {
        let xp = start + i - t - 2;
        let yi = loadu_ps(buf, start + i);
        let x4v = loadu_ps(buf, xp + 4);

        let x2v = _mm_shuffle_ps(x0v, x4v, 0x4e);
        let x1v = _mm_shuffle_ps(x0v, x2v, 0x99);
        let x3v = _mm_shuffle_ps(x2v, x4v, 0x99);

        let yi = _mm_add_ps(yi, _mm_mul_ps(g10v, x2v));
        let yi2 = _mm_add_ps(
            _mm_mul_ps(g11v, _mm_add_ps(x3v, x1v)),
            _mm_mul_ps(g12v, _mm_add_ps(x4v, x0v)),
        );
        let yi = _mm_add_ps(yi, yi2);

        x0v = x4v;
        storeu_ps(buf, start + i, yi);
        i += 4;
    }

    // Intentionally no scalar tail: upstream SSE path only processes i < N-3.
}

/// SSE2 implementation of `celt_float2int16`, equal to the scalar form for every input.
///
/// Upstream has no x86 kernel for this conversion.
#[target_feature(enable = "sse2")]
pub fn celt_float2int16_sse2(input: &[f32], output: &mut [i16]) {
    let scale = _mm_set1_ps(CELT_SIG_SCALE);
    let low = _mm_set1_ps(-32768.0);
    let high = _mm_set1_ps(32767.0);
    let convert = |x: __m128| {
        // `_mm_max_ps` returns its second operand for NaN, so NaN becomes `low` as in the scalar
        // form.
        let x = _mm_max_ps(_mm_mul_ps(x, scale), low);
        _mm_cvtps_epi32(_mm_min_ps(x, high))
    };
    let mut inputs = input.chunks_exact(8);
    let mut outputs = output.chunks_exact_mut(8);
    for (x, y) in (&mut inputs).zip(&mut outputs) {
        let y0 = convert(loadu_ps(x, 0));
        let y4 = convert(loadu_ps(x, 4));
        storeu_epi16(y, 0, _mm_packs_epi32(y0, y4));
    }
    celt_float2int16_scalar(inputs.remainder(), outputs.into_remainder());
}
