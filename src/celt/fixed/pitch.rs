//! Pitch analysis and cross-correlation in fixed point.
// Upstream C: `celt/pitch.c`, `celt/pitch.h`

use super::{
    Q15ONE, SIG_SHIFT,
    lpc::{autocorrelation, compute_lpc},
    math::{
        frac_div32, ilog2, maxabs16, maxabs32, mult16_16, mult16_16_q15, mult16_32_q15, pshr32,
        qconst16, qconst32, rsqrt_norm, vshr32,
    },
};

/// Converts a constant to Q15.
const fn q15(x: f32) -> i16 {
    qconst16(x as f64, 15)
}

/// Returns the inner product of the first `n` values of `x` and `y`.
// Upstream C: celt/pitch.h:celt_inner_prod_c
#[inline]
#[must_use]
pub fn inner_prod(x: &[i16], y: &[i16], n: usize) -> i32 {
    let products = x[..n].iter().zip(&y[..n]).map(|(&x, &y)| mult16_16(x, y));
    // The energy of loud input can exceed 32 bits.
    products.fold(0, i32::wrapping_add)
}

/// Returns the inner products of `x` with `y01` and `y02`.
// Upstream C: celt/pitch.h:dual_inner_prod_c
#[inline]
#[must_use]
pub fn dual_inner_prod(x: &[i16], y01: &[i16], y02: &[i16], n: usize) -> (i32, i32) {
    (inner_prod(x, y01, n), inner_prod(x, y02, n))
}

/// Adds the correlations of `x` and `y` at the lags 0 to 3 to `sum`.
///
/// `x` holds at least `len` values and `y` at least `len + 3`. `len` is at
/// least 3.
// Upstream C: celt/pitch.h:xcorr_kernel_c
#[inline]
pub fn xcorr_kernel(x: &[i16], y: &[i16], sum: &mut [i32; 4], len: usize) {
    debug_assert!(len >= 3);
    for (&x, y) in x[..len].iter().zip(y[..len + 3].windows(4)) {
        for (sum, &y) in sum.iter_mut().zip(y) {
            *sum += mult16_16(x, y);
        }
    }
}

/// Computes the correlations of `x` and `y`, and returns the largest one, or 1 if it is smaller.
///
/// The lags are 0 to `xcorr.len() - 1`. `x` holds at least `len` values, and
/// `y` at least `len + xcorr.len() - 1`.
// Upstream C: celt/pitch.c:celt_pitch_xcorr_c
pub fn pitch_xcorr(x: &[i16], y: &[i16], xcorr: &mut [i32], len: usize) -> i32 {
    debug_assert!(!xcorr.is_empty());
    let (xcorr4, rest) = xcorr.as_chunks_mut::<4>();
    for (i, sum) in xcorr4.iter_mut().enumerate() {
        *sum = [0; 4];
        xcorr_kernel(x, &y[4 * i..], sum, len);
    }
    let first = 4 * xcorr4.len();
    for (i, sum) in rest.iter_mut().enumerate() {
        *sum = inner_prod(x, &y[first + i..], len);
    }
    xcorr.iter().fold(1, |max, &sum| max.max(sum))
}

/// Returns the lags of the two highest normalized correlations in `xcorr`, the highest first.
///
/// `maxcorr` is the largest correlation. Each energy of `y` is shifted right by
/// `yshift` bits.
// Upstream C: celt/pitch.c:find_best_pitch
fn find_best_pitch(xcorr: &[i32], y: &[i16], len: usize, yshift: i32, maxcorr: i32) -> [usize; 2] {
    let energy = |y: i16| mult16_16(y, y) >> yshift;
    let xshift = ilog2(maxcorr) - 14;
    let mut best_num = [-1i16; 2];
    let mut best_den = [0; 2];
    let mut best_pitch = [0, 1];
    let mut syy = 1;
    for &y in &y[..len] {
        syy += energy(y);
    }
    let entering = &y[len..][..xcorr.len()];
    for (i, ((&xcorr, &entering), &leaving)) in xcorr.iter().zip(entering).zip(y).enumerate() {
        if xcorr > 0 {
            let xcorr16 = vshr32(xcorr, xshift) as i16;
            let num = mult16_16_q15(xcorr16, xcorr16) as i16;
            if mult16_32_q15(num, best_den[1]) > mult16_32_q15(best_num[1], syy) {
                if mult16_32_q15(num, best_den[0]) > mult16_32_q15(best_num[0], syy) {
                    best_num = [num, best_num[0]];
                    best_den = [syy, best_den[0]];
                    best_pitch = [i, best_pitch[0]];
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i;
                }
            }
        }
        syy += energy(entering) - energy(leaving);
        syy = syy.max(1);
    }
    best_pitch
}

/// Adds the 5 preceding inputs, weighted by `num` in Q12, to each value of `x`.
// Upstream C: celt/pitch.c:celt_fir5
fn fir5(x: &mut [i16], num: &[i16; 5]) {
    let mut mem = [0i16; 5];
    for x in x {
        let mut sum = i32::from(*x) << SIG_SHIFT;
        for (&num, &mem) in num.iter().zip(&mem) {
            sum += mult16_16(num, mem);
        }
        let [mem0, mem1, mem2, mem3, _] = mem;
        mem = [*x, mem0, mem1, mem2, mem3];
        *x = pshr32(sum, SIG_SHIFT) as i16;
    }
}

/// Mixes and downsamples the channels, and flattens the spectrum for the pitch search.
///
/// `x` holds 1 or 2 channels with at least `len * factor` samples each, and
/// `factor` is 2 or 4. `x_lp` receives `len` samples. `scratch` holds at least
/// `len / 2` values, rounded up, and its contents on entry do not matter.
// Upstream C: celt/pitch.c:pitch_downsample
pub fn pitch_downsample(
    x: &[&[i32]],
    x_lp: &mut [i16],
    len: usize,
    factor: usize,
    scratch: &mut [i32],
) {
    const C1: i16 = q15(0.8);
    let channels = x.len();
    debug_assert!(channels == 1 || channels == 2);
    debug_assert!(factor == 2 || factor == 4);

    let x_lp = &mut x_lp[..len];
    let offset = factor / 2;
    let maxabs = x
        .iter()
        .fold(1, |max, x| maxabs32(&x[..len * factor]).max(max));
    let mut shift = (ilog2(maxabs) - 10).max(0);
    if channels == 2 {
        shift += 1;
    }
    x_lp.fill(0);
    for x in x {
        let sum = (x[offset] >> (shift + 2)) + (x[0] >> (shift + 1));
        x_lp[0] = (i32::from(x_lp[0]) + sum) as i16;
        for (i, x_lp) in x_lp.iter_mut().enumerate().skip(1) {
            let sum = (x[factor * i - offset] >> (shift + 2))
                + (x[factor * i + offset] >> (shift + 2))
                + (x[factor * i] >> (shift + 1));
            *x_lp = (i32::from(*x_lp) + sum) as i16;
        }
    }

    let mut ac = [0; 5];
    let xx = bytemuck::cast_slice_mut(scratch);
    autocorrelation(x_lp, &mut ac, None, 0, 4, xx);

    // Noise floor -40 dB.
    ac[0] += ac[0] >> 13;
    // Lag windowing.
    for (i, ac) in (0i16..).zip(&mut ac).skip(1) {
        *ac -= mult16_32_q15(2 * i * i, *ac);
    }
    let mut lpc = [0; 4];
    compute_lpc(&mut lpc, &ac, const { qconst32(0.001f32 as f64, 31) });
    let mut tmp = Q15ONE;
    for lpc in &mut lpc {
        tmp = mult16_16_q15(const { q15(0.9) }, tmp) as i16;
        *lpc = mult16_16_q15(*lpc, tmp) as i16;
    }
    // Add a zero.
    let delayed = lpc.map(|lpc| mult16_16_q15(C1, lpc));
    let lpc = lpc.map(i32::from);
    let lpc2 = [
        lpc[0] + const { qconst16(0.8f32 as f64, SIG_SHIFT as u32) as i32 },
        lpc[1] + delayed[0],
        lpc[2] + delayed[1],
        lpc[3] + delayed[2],
        delayed[3],
    ];
    fir5(x_lp, &lpc2.map(|lpc| lpc as i16));
}

/// Returns 1 if the peak near `b` lies toward `c`, -1 if it lies toward `a`, and 0 otherwise.
fn interpolate([a, b, c]: [i32; 3]) -> i32 {
    const THRESHOLD: i16 = q15(0.7);
    // The difference of two correlations can exceed 32 bits for loud input.
    if c.wrapping_sub(a) > mult16_32_q15(THRESHOLD, b.wrapping_sub(a)) {
        1
    } else if a.wrapping_sub(c) > mult16_32_q15(THRESHOLD, b.wrapping_sub(c)) {
        -1
    } else {
        0
    }
}

/// Returns the lag at which `y` correlates best with `x_lp`.
///
/// `len`, `max_pitch` and the result count samples at twice the rate of `x_lp` and `y`. `scratch`
/// holds at least [`PITCH_SEARCH_SCRATCH_SIZE`](crate::celt::pitch::PITCH_SEARCH_SCRATCH_SIZE)
/// values, and its contents on entry do not matter.
// Upstream C: celt/pitch.c:pitch_search
pub fn pitch_search(
    x_lp: &[i16],
    y: &[i16],
    len: usize,
    max_pitch: usize,
    scratch: &mut [i32],
) -> usize {
    debug_assert!(len > 0);
    debug_assert!(max_pitch > 0);
    let lag = len + max_pitch;

    let (xcorr, rest) = scratch.split_at_mut(max_pitch >> 1);
    let (x_lp4, rest) = bytemuck::cast_slice_mut(rest).split_at_mut(len >> 2);
    let y_lp4 = &mut rest[..lag >> 2];

    // Downsample by 2 again.
    for (j, x) in x_lp4.iter_mut().enumerate() {
        *x = x_lp[2 * j];
    }
    for (j, y_lp4) in y_lp4.iter_mut().enumerate() {
        *y_lp4 = y[2 * j];
    }

    let max = maxabs16(x_lp4).max(maxabs16(y_lp4)).max(1);
    let mut shift = (ilog2(max) - 14 + ilog2(len as i32) / 2).max(0);
    if shift > 0 {
        for x in x_lp4.iter_mut().chain(&mut *y_lp4) {
            *x >>= shift;
        }
        // Use double the shift for a product.
        shift *= 2;
    }

    // Coarse search with 4x decimation.
    let coarse = &mut xcorr[..max_pitch >> 2];
    let maxcorr = pitch_xcorr(x_lp4, y_lp4, coarse, len >> 2);
    let best_pitch = find_best_pitch(coarse, y_lp4, len >> 2, 0, maxcorr);

    // Finer search with 2x decimation around the coarse candidates.
    let mut maxcorr = 1;
    for (i, xcorr) in xcorr.iter_mut().enumerate() {
        *xcorr = 0;
        if best_pitch.iter().all(|&lag| i.abs_diff(2 * lag) > 2) {
            continue;
        }
        let mut sum = 0i32;
        for (&x, &y) in x_lp[..len >> 1].iter().zip(&y[i..]) {
            // The sum for loud input can exceed 32 bits.
            sum = sum.wrapping_add(mult16_16(x, y) >> shift);
        }
        *xcorr = sum.max(-1);
        maxcorr = maxcorr.max(sum);
    }
    let [best_pitch, _] = find_best_pitch(xcorr, y, len >> 1, shift + 1, maxcorr);

    // Refine by pseudo-interpolation.
    let offset = if best_pitch > 0 && best_pitch < (max_pitch >> 1) - 1 {
        interpolate([best_pitch - 1, best_pitch, best_pitch + 1].map(|lag| xcorr[lag]))
    } else {
        0
    };
    (2 * best_pitch as i32 - offset) as usize
}

/// Returns the normalized correlation in Q15 for the inner product `xy` and both energies.
// Upstream C: celt/pitch.c:compute_pitch_gain
fn compute_pitch_gain(xy: i32, xx: i32, yy: i32) -> i16 {
    if xy == 0 || xx == 0 || yy == 0 {
        return 0;
    }
    let sx = ilog2(xx) - 14;
    let sy = ilog2(yy) - 14;
    let mut shift = sx + sy;
    let mut x2y2 = mult16_16(vshr32(xx, sx) as i16, vshr32(yy, sy) as i16) >> 14;
    if shift & 1 != 0 {
        if x2y2 < 32768 {
            x2y2 <<= 1;
            shift -= 1;
        } else {
            x2y2 >>= 1;
            shift += 1;
        }
    }
    let den = rsqrt_norm(x2y2);
    let g = vshr32(mult16_32_q15(den, xy), (shift >> 1) - 1);
    g.clamp(-32767, 32767) as i16
}

/// For each divisor `k` of the period `t0`, the second multiple of `t0 / k` to check.
// Upstream C: celt/pitch.c:second_check
const SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

/// Looks for any pitch at `t0 / k` that fits as well as `t0`, and returns its gain and period.
///
/// `x` has half the rate of the lengths and periods, so the frame starts at `maxperiod / 2`. The
/// gains are in Q15. `scratch` holds at least `maxperiod / 2 + 1` values, and its contents on
/// entry do not matter.
// Upstream C: celt/pitch.c:remove_doubling
pub fn remove_doubling(
    x: &[i16],
    mut maxperiod: usize,
    mut minperiod: usize,
    mut n: usize,
    mut t0: usize,
    mut prev_period: usize,
    prev_gain: i16,
    scratch: &mut [i32],
) -> (i16, usize) {
    let minperiod0 = minperiod;
    maxperiod /= 2;
    minperiod /= 2;
    t0 /= 2;
    prev_period /= 2;
    n /= 2;
    let x_off = maxperiod;
    t0 = t0.min(maxperiod - 1);
    let mut t = t0;
    let current = &x[x_off..][..n];
    let at_lag = |lag: usize| &x[x_off - lag..];

    let (xx, xy) = dual_inner_prod(current, current, at_lag(t0), n);
    let yy_lookup = &mut scratch[..=maxperiod];
    yy_lookup[0] = xx;
    let mut yy = xx;
    for (i, energy) in yy_lookup.iter_mut().enumerate().skip(1) {
        let (entering, leaving) = (x[x_off - i], x[x_off + n - i]);
        // The energy of loud input can exceed 32 bits.
        yy = yy.wrapping_add(mult16_16(entering, entering));
        yy = yy.wrapping_sub(mult16_16(leaving, leaving));
        *energy = yy.max(0);
    }
    let mut best_xy = xy;
    let mut best_yy = yy_lookup[t0];
    let g0 = compute_pitch_gain(xy, xx, best_yy);
    let mut g = g0;
    // Look for any pitch at T/k.
    for k in 2..=15 {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < minperiod {
            break;
        }
        // Look for another strong correlation at T1b.
        let t1b = if k != 2 {
            (2 * SECOND_CHECK[k] * t0 + k) / (2 * k)
        } else if t1 + t0 > maxperiod {
            t0
        } else {
            t0 + t1
        };
        let (xy, xy2) = dual_inner_prod(current, at_lag(t1), at_lag(t1b), n);
        // The sum of two correlations or energies can exceed 32 bits for loud input.
        let xy = xy.wrapping_add(xy2) >> 1;
        let yy = yy_lookup[t1].wrapping_add(yy_lookup[t1b]) >> 1;
        let g1 = compute_pitch_gain(xy, xx, yy);
        let cont = if t1.abs_diff(prev_period) <= 1 {
            prev_gain
        } else if t1.abs_diff(prev_period) <= 2 && 5 * k * k < t0 {
            prev_gain >> 1
        } else {
            0
        };
        let threshold = |min: i16, share: i16| {
            i32::from(min).max(mult16_16_q15(share, g0) - i32::from(cont)) as i16
        };
        // Bias against very high pitch (very short period) to avoid false-positives due to
        // short-term correlation. The first condition below includes the second one.
        let thresh = if t1 < 3 * minperiod {
            threshold(const { q15(0.4) }, const { q15(0.85) })
        } else if t1 < 2 * minperiod {
            threshold(const { q15(0.5) }, const { q15(0.9) })
        } else {
            threshold(const { q15(0.3) }, const { q15(0.7) })
        };
        if g1 > thresh {
            best_xy = xy;
            best_yy = yy;
            t = t1;
            g = g1;
        }
    }
    // A real short period fits better than the lags below it, and low-frequency noise does not.
    if t < 2 * minperiod {
        let (t1, t2) = (t * 5 / 8, t * 6 / 8);
        let (xy, xy2) = dual_inner_prod(current, at_lag(t1), at_lag(t2), n);
        let g1 = compute_pitch_gain(xy, xx, yy_lookup[t1]);
        let g2 = compute_pitch_gain(xy2, xx, yy_lookup[t2]);
        if g1 >= g || g2 >= g {
            g = 0;
        }
    }
    best_xy = best_xy.max(0);
    let pg = if best_yy <= best_xy {
        Q15ONE
    } else {
        // The energy can be `i32::MAX`.
        (frac_div32(best_xy, best_yy.wrapping_add(1)) >> 16) as i16
    };
    let xcorr = [t - 1, t, t + 1].map(|lag| inner_prod(current, at_lag(lag), n));
    let period = (2 * t as i32 + interpolate(xcorr)) as usize;
    (pg.min(g), period.max(minperiod0))
}
