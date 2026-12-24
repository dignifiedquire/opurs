//! Pitch analysis and cross-correlation.
//!
//! Upstream C: `celt/pitch.c`

use std::array;

use crate::{
    arch::Arch,
    celt::{
        comb_filter::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD},
        lpc::{autocorrelation, compute_lpc},
        math::{cold_path, sqrt, udiv},
    },
};

// The longest pitch search input is the decoder's PLC buffer, or a QEXT encoder frame.
#[cfg(not(feature = "qext"))]
const MAX_SEARCH_LEN: usize = 1328;
#[cfg(feature = "qext")]
const MAX_SEARCH_LEN: usize = 1920;
// QEXT doubles the encoder's comb filter periods, the longest lags.
#[cfg(not(feature = "qext"))]
const MAX_QEXT_SCALE: usize = 1;
#[cfg(feature = "qext")]
const MAX_QEXT_SCALE: usize = 2;
const MAX_DOUBLING_PERIOD: usize = COMBFILTER_MAXPERIOD as usize * MAX_QEXT_SCALE;
const MAX_SEARCH_PITCH: usize =
    MAX_DOUBLING_PERIOD - 3 * COMBFILTER_MINPERIOD as usize * MAX_QEXT_SCALE;
/// Scratch values [`pitch_search`] needs for the longest input and lag.
pub(crate) const PITCH_SEARCH_SCRATCH_SIZE: usize =
    (MAX_SEARCH_LEN >> 2) + ((MAX_SEARCH_LEN + MAX_SEARCH_PITCH) >> 2) + (MAX_SEARCH_PITCH >> 1);
/// Scratch values [`remove_doubling`] needs for the longest period.
pub(crate) const REMOVE_DOUBLING_SCRATCH_SIZE: usize = MAX_DOUBLING_PERIOD / 2 + 1;

/// Returns the greater of `a` and `b`, or `b` if either is NaN.
///
/// Upstream C: celt/arch.h:MAX32
#[must_use]
#[inline]
pub(crate) fn max32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

// -- Dispatch wrappers --
// When the `simd` feature is enabled, these route through the SIMD dispatch layer.
// Otherwise, they call the scalar implementations directly.

/// Dispatch wrapper for `inner_prods`.
#[cfg(feature = "simd")]
#[inline]
#[must_use]
pub(crate) fn inner_prods<const N: usize>(
    pairs: [(&[f32], &[f32]); N],
    n: usize,
    arch: Arch,
) -> [f32; N] {
    super::simd::inner_prods(pairs, n, arch)
}

/// Dispatch wrapper for `inner_prods` (scalar-only build).
#[cfg(not(feature = "simd"))]
#[inline]
#[must_use]
pub(crate) fn inner_prods<const N: usize>(
    pairs: [(&[f32], &[f32]); N],
    n: usize,
    _arch: Arch,
) -> [f32; N] {
    inner_prods_scalar(pairs, n)
}

/// Returns the inner products of `x` with `y01` and `y02`.
///
/// Upstream C: celt/pitch.h:dual_inner_prod
#[inline]
#[must_use]
pub fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32], n: usize, arch: Arch) -> (f32, f32) {
    inner_prods([(x, y01), (x, y02)], n, arch).into()
}

/// Dispatch wrapper for `xcorr_kernel`.
///
/// Upstream C: celt/pitch.h:xcorr_kernel
#[cfg(feature = "simd")]
#[inline]
pub fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize, arch: Arch) {
    super::simd::xcorr_kernel(x, y, sum, len, arch);
}

/// Dispatch wrapper for `xcorr_kernel` (scalar-only build).
///
/// Upstream C: celt/pitch.h:xcorr_kernel
#[cfg(not(feature = "simd"))]
#[inline]
pub fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize, _arch: Arch) {
    xcorr_kernel_scalar(x, y, sum, len);
}

/// Returns the inner product of `x` and `y`.
///
/// Upstream C: celt/pitch.h:celt_inner_prod
#[inline]
#[must_use]
pub fn inner_prod(x: &[f32], y: &[f32], n: usize, arch: Arch) -> f32 {
    let [xy] = inner_prods([(x, y)], n, arch);
    xy
}

/// Dispatch wrapper for `pitch_xcorr`.
///
/// Upstream C: celt/pitch.h:celt_pitch_xcorr
#[cfg(feature = "simd")]
#[inline]
pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, arch: Arch) {
    super::simd::pitch_xcorr(x, y, xcorr, len, arch);
}

/// Dispatch wrapper for `pitch_xcorr` (scalar-only build).
///
/// Upstream C: celt/pitch.h:celt_pitch_xcorr
#[cfg(not(feature = "simd"))]
#[inline]
pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, _arch: Arch) {
    pitch_xcorr_scalar(x, y, xcorr, len);
}

/// Returns the inner products of the first `n` values of each pair of slices.
///
/// Every sum adds its products in order, whatever the number of pairs.
// Each sum waits for its own previous value, so a few of them take as long as one.
#[inline]
#[must_use]
pub(crate) fn inner_prods_scalar<const N: usize>(
    pairs: [(&[f32], &[f32]); N],
    n: usize,
) -> [f32; N] {
    // `map` is not inlined in every build, and the loop then checks every index.
    let pairs: [(&[f32], &[f32]); N] = array::from_fn(|k| (&pairs[k].0[..n], &pairs[k].1[..n]));
    let mut sums = [0.0f32; N];
    for i in 0..n {
        for k in 0..N {
            let (x, y) = pairs[k];
            sums[k] += x[i] * y[i];
        }
    }
    sums
}

///
/// 4-way cross-correlation kernel. Computes 4 consecutive correlation values.
/// `x` must have at least `len` elements.
/// `y` must have at least `len + 3` elements.
/// Results are accumulated into `sum[0..4]`.
///
/// When the `simd` feature is enabled, callers should use the dispatch layer
/// in `celt::simd::xcorr_kernel` instead of calling this directly.
/// Upstream C: celt/pitch.c:xcorr_kernel_c
#[inline]
pub fn xcorr_kernel_scalar(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    debug_assert!(len >= 3);
    // Pre-slice to hoist bounds checks out of the hot loop.
    let x = &x[..len];
    let y = &y[..len + 3];
    let mut y_0: f32;
    let mut y_1: f32;
    let mut y_2: f32;
    let mut y_3: f32 = 0.0;
    let mut xi = 0usize;
    let mut yi = 0usize;
    y_0 = y[yi];
    yi += 1;
    y_1 = y[yi];
    yi += 1;
    y_2 = y[yi];
    yi += 1;
    let mut j = 0usize;
    while j < len - 3 {
        let tmp = x[xi];
        xi += 1;
        y_3 = y[yi];
        yi += 1;
        sum[0] += tmp * y_0;
        sum[1] += tmp * y_1;
        sum[2] += tmp * y_2;
        sum[3] += tmp * y_3;

        let tmp = x[xi];
        xi += 1;
        y_0 = y[yi];
        yi += 1;
        sum[0] += tmp * y_1;
        sum[1] += tmp * y_2;
        sum[2] += tmp * y_3;
        sum[3] += tmp * y_0;

        let tmp = x[xi];
        xi += 1;
        y_1 = y[yi];
        yi += 1;
        sum[0] += tmp * y_2;
        sum[1] += tmp * y_3;
        sum[2] += tmp * y_0;
        sum[3] += tmp * y_1;

        let tmp = x[xi];
        xi += 1;
        y_2 = y[yi];
        yi += 1;
        sum[0] += tmp * y_3;
        sum[1] += tmp * y_0;
        sum[2] += tmp * y_1;
        sum[3] += tmp * y_2;

        j += 4;
    }
    if j < len {
        let tmp = x[xi];
        xi += 1;
        y_3 = y[yi];
        yi += 1;
        sum[0] += tmp * y_0;
        sum[1] += tmp * y_1;
        sum[2] += tmp * y_2;
        sum[3] += tmp * y_3;
        j += 1;
    }
    if j < len {
        let tmp = x[xi];
        xi += 1;
        y_0 = y[yi];
        yi += 1;
        sum[0] += tmp * y_1;
        sum[1] += tmp * y_2;
        sum[2] += tmp * y_3;
        sum[3] += tmp * y_0;
        j += 1;
    }
    if j < len {
        let tmp = x[xi];
        y_1 = y[yi];
        sum[0] += tmp * y_2;
        sum[1] += tmp * y_3;
        sum[2] += tmp * y_0;
        sum[3] += tmp * y_1;
    }
}

/// Upstream C: celt/pitch.h:celt_inner_prod_c
#[inline]
#[must_use]
pub fn inner_prod_scalar(x: &[f32], y: &[f32], n: usize) -> f32 {
    let [xy] = inner_prods_scalar([(x, y)], n);
    xy
}

///
/// Finds the two best pitch candidates from cross-correlation values.
/// Returns `[best_pitch_0, best_pitch_1]`.
/// Upstream C: celt/pitch.c:find_best_pitch
fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize) -> [i32; 2] {
    let mut syy: f32 = 1.0;
    let mut best_num: [f32; 2] = [-1.0, -1.0];
    let mut best_den: [f32; 2] = [0.0, 0.0];
    let mut best_pitch: [i32; 2] = [0, 1];
    for yj in &y[..len] {
        syy += yj * yj;
    }
    let leaving = &y[..xcorr.len()];
    let entering = &y[len..][..xcorr.len()];
    for (i, &xcorr) in xcorr.iter().enumerate() {
        if xcorr > 0.0 {
            let xcorr16 = xcorr * 1e-12f32;
            let num = xcorr16 * xcorr16;
            if num * best_den[1] > best_num[1] * syy {
                if num * best_den[0] > best_num[0] * syy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best_pitch[1] = best_pitch[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best_pitch[0] = i as i32;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i as i32;
                }
            }
        }
        // C: syy += A - B, i.e. syy + (A - B), not (syy + A) - B.
        syy += entering[i] * entering[i] - leaving[i] * leaving[i];
        // A rare branch keeps the clamp out of the chain of sums.
        if syy < 1.0 {
            cold_path();
            syy = 1.0;
        }
    }
    best_pitch
}

///
/// 5-tap FIR filter applied in-place.
/// Upstream C: celt/pitch.c:celt_fir5
fn fir5(x: &mut [f32], num: &[f32; 5]) {
    let num0 = num[0];
    let num1 = num[1];
    let num2 = num[2];
    let num3 = num[3];
    let num4 = num[4];
    let mut mem0: f32 = 0.0;
    let mut mem1: f32 = 0.0;
    let mut mem2: f32 = 0.0;
    let mut mem3: f32 = 0.0;
    let mut mem4: f32 = 0.0;
    for xi in x.iter_mut() {
        let mut sum = *xi;
        sum += num0 * mem0;
        sum += num1 * mem1;
        sum += num2 * mem2;
        sum += num3 * mem3;
        sum += num4 * mem4;
        mem4 = mem3;
        mem3 = mem2;
        mem2 = mem1;
        mem1 = mem0;
        mem0 = *xi;
        *xi = sum;
    }
}

/// Returns every `FACTOR`-th sample from the second on, each smoothed over its neighborhood.
#[inline(always)]
fn smooth_and_decimate<const FACTOR: usize>(x: &[f32]) -> impl Iterator<Item = f32> + '_ {
    let offset = FACTOR / 2;
    let chunks = x.as_chunks::<FACTOR>().0;
    chunks.iter().zip(&chunks[1..]).map(move |(before, chunk)| {
        0.25f32 * before[offset] + 0.25f32 * chunk[offset] + 0.5f32 * chunk[0]
    })
}

/// Writes every `FACTOR`-th sample of the sum of the channels `x` to `out`, each smoothed over its
/// neighborhood.
// A constant factor lets the loops vectorize.
fn mix_and_decimate<const FACTOR: usize>(x: &[&[f32]], out: &mut [f32]) {
    let first = |x: &[f32]| 0.25f32 * x[FACTOR / 2] + 0.5f32 * x[0];
    let (out0, out) = out.split_at_mut(1);
    let channel = smooth_and_decimate::<FACTOR>(x[0]);
    out0[0] = first(x[0]);
    if let [_, second] = x {
        for ((out, y0), y1) in out
            .iter_mut()
            .zip(channel)
            .zip(smooth_and_decimate::<FACTOR>(second))
        {
            *out = y0 + y1;
        }
        out0[0] += first(second);
    } else {
        for (out, y) in out.iter_mut().zip(channel) {
            *out = y;
        }
    }
}

///
/// Downsamples and LPC-filters audio for pitch analysis.
/// `x` contains 1 or 2 channel slices of length at least `len*factor`, and `factor` is 2 or 4.
/// `x_lp` receives the downsampled output of length `len`.
/// Upstream C: celt/pitch.c:pitch_downsample
pub fn pitch_downsample(x: &[&[f32]], x_lp: &mut [f32], len: usize, factor: usize, arch: Arch) {
    let channels = x.len();
    debug_assert!(channels == 1 || channels == 2);
    debug_assert!(factor == 2 || factor == 4);
    debug_assert!(x[0].len() >= len * factor);
    debug_assert!(x_lp.len() >= len);

    let mut ac: [f32; 5] = [0.0; 5];
    let mut tmp: f32 = 1.0;
    let mut lpc: [f32; 4] = [0.0; 4];
    let mut lpc2: [f32; 5] = [0.0; 5];
    let c1: f32 = 0.8f32;

    if factor == 2 {
        mix_and_decimate::<2>(x, &mut x_lp[..len]);
    } else {
        mix_and_decimate::<4>(x, &mut x_lp[..len]);
    }

    autocorrelation(&x_lp[..len], &mut ac, None, 0, 4, &mut [], arch);

    // Noise floor -40 dB.
    ac[0] *= 1.0001f32;
    // Lag windowing.
    for (i, ac_i) in ac.iter_mut().enumerate().take(5).skip(1) {
        *ac_i -= *ac_i * (0.008f32 * i as f32) * (0.008f32 * i as f32);
    }
    compute_lpc(&mut lpc, &ac);
    for lpc_val in lpc.iter_mut() {
        tmp *= 0.9f32;
        *lpc_val *= tmp;
    }
    // Add a zero.
    lpc2[0] = lpc[0] + 0.8f32;
    lpc2[1] = lpc[1] + c1 * lpc[0];
    lpc2[2] = lpc[2] + c1 * lpc[1];
    lpc2[3] = lpc[3] + c1 * lpc[2];
    lpc2[4] = c1 * lpc[3];
    fir5(&mut x_lp[..len], &lpc2);
}

///
/// Cross-correlation for pitch analysis.
/// `x` must have at least `len` elements.
/// `y` must have at least `len + max_pitch` elements (where `max_pitch = xcorr.len()`).
/// Results are written to `xcorr[0..max_pitch]`.
///
/// When the `simd` feature is enabled, callers should use the dispatch layer
/// in `celt::simd::pitch_xcorr` instead of calling this directly.
/// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
pub fn pitch_xcorr_scalar(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize) {
    let max_pitch = xcorr.len();
    debug_assert!(max_pitch > 0);
    // Unrolled version of pitch correlation (faster on x86/ARM in upstream).
    let mut i = 0i32;
    while i < max_pitch as i32 - 3 {
        let mut sum: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
        xcorr_kernel_scalar(&x[..len], &y[i as usize..], &mut sum, len);
        xcorr[i as usize] = sum[0];
        xcorr[i as usize + 1] = sum[1];
        xcorr[i as usize + 2] = sum[2];
        xcorr[i as usize + 3] = sum[3];
        i += 4;
    }
    // In case max_pitch isn't a multiple of 4, do the non-unrolled tail.
    while (i as usize) < max_pitch {
        xcorr[i as usize] = inner_prod_scalar(x, &y[i as usize..], len);
        i += 1;
    }
}

///
/// Pitch search: finds the best pitch period.
/// Returns the pitch index. `scratch` holds at least `PITCH_SEARCH_SCRATCH_SIZE` values, and
/// its contents on entry do not matter.
/// Upstream C: celt/pitch.c:pitch_search
pub fn pitch_search(
    x_lp: &[f32],
    y: &[f32],
    len: i32,
    max_pitch: i32,
    scratch: &mut [f32],
    arch: Arch,
) -> i32 {
    debug_assert!(len > 0);
    debug_assert!(max_pitch > 0);
    debug_assert!(len as usize <= MAX_SEARCH_LEN);
    debug_assert!(max_pitch as usize <= MAX_SEARCH_PITCH);
    let lag: i32 = len + max_pitch;

    let (x_lp4, rest) = scratch.split_at_mut((len >> 2) as usize);
    let (y_lp4, rest) = rest.split_at_mut((lag >> 2) as usize);
    let xcorr = &mut rest[..(max_pitch >> 1) as usize];

    for j in 0..(len >> 2) as usize {
        x_lp4[j] = x_lp[2 * j];
    }
    for j in 0..(lag >> 2) as usize {
        y_lp4[j] = y[2 * j];
    }

    // Coarse search with 4x decimation.
    pitch_xcorr(
        x_lp4,
        y_lp4,
        &mut xcorr[..(max_pitch >> 2) as usize],
        (len >> 2) as usize,
        arch,
    );

    let best_pitch = find_best_pitch(
        &xcorr[..(max_pitch >> 2) as usize],
        y_lp4,
        (len >> 2) as usize,
    );

    // Finer search with 2x decimation around coarse candidates.
    xcorr.fill(0.0);
    for coarse in best_pitch {
        // Lags outside the search repeat the first or last one and its value.
        let lags: [usize; 5] =
            array::from_fn(|k| (2 * coarse - 2 + k as i32).clamp(0, (max_pitch >> 1) - 1) as usize);
        let sums = inner_prods(lags.map(|lag| (x_lp, &y[lag..])), (len >> 1) as usize, arch);
        for (lag, sum) in lags.into_iter().zip(sums) {
            xcorr[lag] = max32(-1.0f32, sum);
        }
    }

    // Every lag past the candidates correlates to zero and is never the best.
    let searched = (2 * best_pitch[0].max(best_pitch[1]) + 3).min(max_pitch >> 1) as usize;
    let best_pitch = find_best_pitch(&xcorr[..searched], y, (len >> 1) as usize);

    // Refine by pseudo-interpolation.
    let offset;
    if best_pitch[0] > 0 && best_pitch[0] < (max_pitch >> 1) - 1 {
        let a = xcorr[(best_pitch[0] - 1) as usize];
        let b = xcorr[best_pitch[0] as usize];
        let c = xcorr[(best_pitch[0] + 1) as usize];
        if c - a > 0.7f32 * (b - a) {
            offset = 1;
        } else if a - c > 0.7f32 * (b - c) {
            offset = -1;
        } else {
            offset = 0;
        }
    } else {
        offset = 0;
    }
    2 * best_pitch[0] - offset
}

/// Upstream C: celt/pitch.c:compute_pitch_gain
fn compute_pitch_gain(xy: f32, xx: f32, yy: f32) -> f32 {
    xy / sqrt(1.0f32 + xx * yy)
}

/// Upstream C: celt/pitch.c:second_check
const SECOND_CHECK: [i32; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

///
/// Removes pitch period doubling/tripling.
/// `x` is the full pitch buffer; `maxperiod` is the offset into `x` where
/// the current frame starts (corresponding to `x += maxperiod` in the C code).
/// `T0` is the initial pitch period (modified in place).
/// `scratch` holds at least `REMOVE_DOUBLING_SCRATCH_SIZE` values, and its contents on entry do
/// not matter.
/// Returns the pitch gain.
/// Upstream C: celt/pitch.c:remove_doubling
pub fn remove_doubling(
    x: &[f32],
    mut maxperiod: i32,
    mut minperiod: i32,
    mut n: i32,
    t0: &mut i32,
    mut prev_period: i32,
    prev_gain: f32,
    scratch: &mut [f32],
    arch: Arch,
) -> f32 {
    let mut t: i32;

    let mut g: f32;

    let mut pg: f32;
    let mut xy: f32;

    let mut yy: f32;
    let mut best_xy: f32;
    let mut best_yy: f32;

    let minperiod0: i32 = minperiod;
    maxperiod /= 2;
    minperiod /= 2;
    *t0 /= 2;
    prev_period /= 2;
    n /= 2;
    // x_off is the offset into the buffer (equivalent to x += maxperiod in C)
    let x_off = maxperiod as usize;
    if *t0 >= maxperiod {
        *t0 = maxperiod - 1;
    }
    let t0_val: i32 = *t0;
    t = t0_val;
    // Each candidate period, with the second lag that has to confirm it.
    let mut candidates = [(0i32, 0i32); 14];
    let mut count = 0;
    for k in 2..=15 {
        let t1 = udiv((2 * t0_val + k) as u32, (2 * k) as u32) as i32;
        if t1 < minperiod {
            break;
        }
        let t1b;
        if k == 2 {
            if t1 + t0_val > maxperiod {
                t1b = t0_val;
            } else {
                t1b = t0_val + t1;
            }
        } else {
            t1b = udiv(
                (2 * SECOND_CHECK[k as usize] * t0_val + k) as u32,
                (2 * k) as u32,
            ) as i32;
        }
        candidates[count] = (t1, t1b);
        count += 1;
    }
    let candidates = &candidates[..count];

    let current = &x[x_off..][..n as usize];
    let at_lag = |lag: i32| (current, &x[x_off - lag as usize..]);
    let [xx, xy_val] = inner_prods([(current, current), at_lag(t0_val)], n as usize, arch);
    xy = xy_val;
    let mut products = [[0.0f32; 2]; 14];
    for (products, pair) in products.chunks_mut(2).zip(candidates.chunks(2)) {
        let [(t1, t1b), (t2, t2b)] = [pair[0], pair[pair.len() - 1]];
        let lags = [t1, t1b, t2, t2b].map(at_lag);
        let [xy1, xy1b, xy2, xy2b] = inner_prods(lags, n as usize, arch);
        products.copy_from_slice(&[[xy1, xy1b], [xy2, xy2b]]);
    }

    let longest = candidates
        .iter()
        .fold(t0_val, |longest, &(t1, t1b)| longest.max(t1).max(t1b)) as usize;
    let yy_lookup = &mut scratch[..=longest];
    yy_lookup[0] = xx;
    yy = xx;
    let entering = x[x_off - longest..x_off].iter().rev();
    let leaving = x[x_off + n as usize - longest..][..longest].iter().rev();
    for ((energy, entering), leaving) in yy_lookup[1..].iter_mut().zip(entering).zip(leaving) {
        // Match C left-associative evaluation: (yy + add) - sub.
        yy += entering * entering;
        yy -= leaving * leaving;
        *energy = max32(0.0f32, yy);
    }
    yy = yy_lookup[t0_val as usize];
    best_xy = xy;
    best_yy = yy;
    let g0: f32 = compute_pitch_gain(xy, xx, yy);
    g = g0;
    for ((k, &(t1, t1b)), [xy_new, xy2_new]) in (2..).zip(candidates).zip(products) {
        xy = 0.5f32 * (xy_new + xy2_new);
        yy = 0.5f32 * (yy_lookup[t1 as usize] + yy_lookup[t1b as usize]);
        let g1 = compute_pitch_gain(xy, xx, yy);
        let mut cont: f32 = 0.0;
        if (t1 - prev_period).abs() <= 1 {
            cont = prev_gain;
        } else if (t1 - prev_period).abs() <= 2 && 5 * k * k < t0_val {
            cont = 0.5f32 * prev_gain;
        }
        let mut thresh = max32(0.3f32, 0.7f32 * g0 - cont);
        if t1 < 3 * minperiod {
            thresh = max32(0.4f32, 0.85f32 * g0 - cont);
        } else if t1 < 2 * minperiod {
            thresh = max32(0.5f32, 0.9f32 * g0 - cont);
        }
        if g1 > thresh {
            best_xy = xy;
            best_yy = yy;
            t = t1;
            g = g1;
        }
    }
    best_xy = max32(0.0f32, best_xy);
    if best_yy <= best_xy {
        pg = 1.0;
    } else {
        pg = best_xy / (best_yy + 1.0);
    }
    let xcorr = inner_prods([t - 1, t, t + 1].map(at_lag), n as usize, arch);
    let offset: i32 = if xcorr[2] - xcorr[0] > 0.7f32 * (xcorr[1] - xcorr[0]) {
        1
    } else if xcorr[0] - xcorr[2] > 0.7f32 * (xcorr[1] - xcorr[2]) {
        -1
    } else {
        0
    };
    if pg > g {
        pg = g;
    }
    *t0 = 2 * t + offset;
    if *t0 < minperiod0 {
        *t0 = minperiod0;
    }
    pg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arch::opus_select_arch, test_rng::TestRng};

    fn gen_f32(len: usize, seed: u32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        let mut rng = TestRng::from_iseed(seed);
        for _ in 0..len {
            v.push(rng.next_f32());
        }
        v
    }

    // SSE reorders floating-point operations (4-wide parallel accumulation vs
    // sequential scalar), producing slightly different rounding at the last ULP.
    // This is expected and matches the C reference behavior (xcorr_kernel_sse
    // vs xcorr_kernel_c also differ at the ULP level). Bit-exact codec output
    // is verified by the integration tests and vector tests.
    const MAX_REL_ERR: f32 = 5e-4;

    fn approx_eq(a: f32, b: f32, label: &str) {
        if a == b {
            return;
        }
        let max_abs = a.abs().max(b.abs());
        if max_abs < 1e-10 {
            return;
        }
        let rel = (a - b).abs() / max_abs;
        assert!(rel < MAX_REL_ERR, "{label}: {a} vs {b} (rel err {rel})",);
    }

    #[test]
    fn test_celt_inner_prod_close_to_scalar() {
        let arch = opus_select_arch();
        for &n in &[0, 1, 3, 4, 7, 8, 15, 16, 63, 64, 100, 240, 480, 960] {
            let x = gen_f32(n, 42);
            let y = gen_f32(n, 123);
            let scalar = inner_prod_scalar(&x, &y, n);
            let dispatch = inner_prod(&x, &y, n, arch);
            approx_eq(scalar, dispatch, &format!("inner_prod n={n}"));
        }
    }

    #[test]
    fn test_dual_inner_prod_close_to_scalar() {
        let arch = opus_select_arch();
        for &n in &[0, 1, 3, 4, 7, 8, 15, 16, 63, 64, 100, 240, 480, 960] {
            let x = gen_f32(n, 42);
            let y01 = gen_f32(n, 123);
            let y02 = gen_f32(n, 456);
            let (s1, s2) = dual_inner_prod(&x, &y01, &y02, n, Arch::Scalar);
            let (d1, d2) = dual_inner_prod(&x, &y01, &y02, n, arch);
            approx_eq(s1, d1, &format!("dual_inner_prod xy01 n={n}"));
            approx_eq(s2, d2, &format!("dual_inner_prod xy02 n={n}"));
        }
    }

    #[test]
    fn grouped_inner_products_equal_single_ones() {
        for arch in [Arch::Scalar, opus_select_arch()] {
            for n in [0, 1, 3, 4, 7, 8, 15, 63, 240, 961] {
                let x = gen_f32(n, 42);
                let y = gen_f32(n + 4, 123);
                let grouped: [f32; 5] = inner_prods(array::from_fn(|k| (&x[..], &y[k..])), n, arch);
                let single: [f32; 5] = array::from_fn(|k| inner_prod(&x, &y[k..], n, arch));
                assert_eq!(grouped, single, "n={n}");
            }
        }
    }

    #[test]
    fn test_xcorr_kernel_close_to_scalar() {
        let arch = opus_select_arch();
        for &n in &[3, 4, 7, 8, 15, 16, 63, 64, 100, 240, 480, 960] {
            let x = gen_f32(n, 42);
            let y = gen_f32(n + 3, 123);

            let mut sum_scalar = [0.0f32; 4];
            let mut sum_dispatch = [0.0f32; 4];

            xcorr_kernel_scalar(&x, &y, &mut sum_scalar, n);
            xcorr_kernel(&x, &y, &mut sum_dispatch, n, arch);

            for i in 0..4 {
                approx_eq(
                    sum_scalar[i],
                    sum_dispatch[i],
                    &format!("xcorr_kernel[{i}] n={n}"),
                );
            }
        }
    }

    #[test]
    fn test_celt_pitch_xcorr_close_to_scalar() {
        let arch = opus_select_arch();
        for &(len, max_pitch) in &[(64, 16), (240, 60), (480, 120), (960, 240)] {
            let x = gen_f32(len, 42);
            let y = gen_f32(len + max_pitch, 123);

            let mut xcorr_s = vec![0.0f32; max_pitch];
            let mut xcorr_d = vec![0.0f32; max_pitch];

            pitch_xcorr_scalar(&x, &y, &mut xcorr_s, len);
            pitch_xcorr(&x, &y, &mut xcorr_d, len, arch);

            for i in 0..max_pitch {
                approx_eq(
                    xcorr_s[i],
                    xcorr_d[i],
                    &format!("pitch_xcorr[{i}] len={len}"),
                );
            }
        }
    }

    #[test]
    fn test_pitch_downsample_supports_factor4() {
        let arch = opus_select_arch();
        let len = 128usize;
        let factor = 4usize;
        let x0 = gen_f32(len * factor, 7);
        let x1 = gen_f32(len * factor, 11);
        let mut out = vec![0.0f32; len];
        pitch_downsample(&[&x0, &x1], &mut out, len, factor, arch);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
