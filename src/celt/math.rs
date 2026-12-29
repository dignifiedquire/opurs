//! Floating-point and integer math operations.
// Upstream C: `celt/mathops.c`
// Upstream C: `celt/bands.c`
// Upstream C: `celt/entcode.h`

use core::{f32::consts::PI, f64, mem};

use crate::{arch::Arch, float};

// Upstream C: celt/arch.h:EPSILON
pub(crate) const EPSILON: f32 = 1e-15;
// Upstream C: celt/arch.h:VERY_SMALL
pub(crate) const VERY_SMALL: f32 = 1e-30;
// Upstream C: celt/arch.h:Q15ONE
pub(crate) const Q15ONE: f32 = 1.0;

// Upstream C: celt/mathops.h:cA
const C_A: f32 = 0.43157974f32;
// Upstream C: celt/mathops.h:cB
const C_B: f32 = 0.678_484_f32;
// Upstream C: celt/mathops.h:cC
const C_C: f32 = 0.08595542f32;
// Upstream C: celt/mathops.h:cE
const C_E: f32 = PI / 2_f32;

/// Approximates `atan2(y, x)` in radians.
///
/// For very small values, we don't care about the answer, so we can just return
/// 0.
// Upstream C: celt/mathops.h:fast_atan2f
#[inline]
#[must_use]
pub(crate) fn fast_atan2f(y: f32, x: f32) -> f32 {
    let x2 = x * x;
    let y2 = y * y;
    if x2 + y2 < 1e-18f32 {
        return 0.0f32;
    }
    if x2 < y2 {
        let den = (y2 + C_B * x2) * (y2 + C_C * x2);
        -x * y * (y2 + C_A * x2) / den + (if y < 0.0f32 { -C_E } else { C_E })
    } else {
        let den = (x2 + C_B * y2) * (x2 + C_C * y2);
        x * y * (x2 + C_A * y2) / den + (if y < 0.0f32 { -C_E } else { C_E })
            - (if x * y < 0.0f32 { -C_E } else { C_E })
    }
}

/// Calculates `2 / pi` times the arctangent of `x`, for an `x` from 0 to 1.
///
/// This uses a Remez approximation of order 15, incorporating only odd-powered
/// terms.
// Upstream C: celt/mathops.h:celt_atan_norm
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
fn atan_norm(x: f32) -> f32 {
    const ATAN2_2_OVER_PI: f32 = 0.636619772367581f32;
    let x_sq = x * x;

    const ATAN2_COEFF_A03: f32 = -3.3331659436225891113281250000e-01;
    const ATAN2_COEFF_A05: f32 = 1.99627041816711425781250000000e-01;
    const ATAN2_COEFF_A07: f32 = -1.3976582884788513183593750000e-01;
    const ATAN2_COEFF_A09: f32 = 9.79423448443412780761718750000e-02;
    const ATAN2_COEFF_A11: f32 = -5.7773590087890625000000000000e-02;
    const ATAN2_COEFF_A13: f32 = 2.30401363223791122436523437500e-02;
    const ATAN2_COEFF_A15: f32 = -4.3554059229791164398193359375e-03;

    ATAN2_2_OVER_PI
        * (x + x
            * x_sq
            * (ATAN2_COEFF_A03
                + x_sq
                    * (ATAN2_COEFF_A05
                        + x_sq
                            * (ATAN2_COEFF_A07
                                + x_sq
                                    * (ATAN2_COEFF_A09
                                        + x_sq
                                            * (ATAN2_COEFF_A11
                                                + x_sq
                                                    * (ATAN2_COEFF_A13
                                                        + x_sq * ATAN2_COEFF_A15)))))))
}

/// Approximates `2 / pi * atan2(y, x)` for positive values, or returns 0 if both are nearly 0.
///
/// The result lies between 0 and 1.
// Upstream C: celt/mathops.h:celt_atan2p_norm
#[inline]
#[must_use]
pub fn atan2p_norm(y: f32, x: f32) -> f32 {
    if (x * x + y * y) < 1e-18f32 {
        return 0.0;
    }
    if y < x {
        atan_norm(y / x)
    } else {
        1.0f32 - atan_norm(x / y)
    }
}

/// The result of a search for samples outside of `[-1, 1]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Peaks {
    Absent,
    Found,
}

/// Limits samples to `[-2, 2]`, and searches them for peaks first.
///
/// A NaN sample stays NaN and is no peak.
// Upstream C: celt/mathops.h:opus_limit2_checkwithin1
#[inline]
pub fn limit_and_find_peaks(samples: &mut [f32], arch: Arch) -> Peaks {
    #[cfg(feature = "simd")]
    return super::simd::limit_and_find_peaks(samples, arch);
    #[cfg(not(feature = "simd"))]
    {
        let _ = arch;
        limit_and_find_peaks_scalar(samples)
    }
}

/// Limits samples to `[-2, 2]`, and searches them for peaks first.
// Upstream C: celt/mathops.c:opus_limit2_checkwithin1_c
#[inline]
pub(crate) fn limit_and_find_peaks_scalar(samples: &mut [f32]) -> Peaks {
    // The maximum of the samples would let a NaN sample hide a peak.
    let has_peaks = samples
        .chunks(64)
        .any(|chunk| chunk.iter().fold(false, |found, x| found | (x.abs() > 1.)));
    if !has_peaks {
        return Peaks::Absent;
    }
    // Upstream's FMAX and FMIN are comparisons that keep a NaN sample. `f32::max` and `f32::min`
    // would replace it with a bound.
    for sample in samples {
        let floored = if -2.0f32 > *sample { -2.0 } else { *sample };
        *sample = if 2.0f32 < floored { 2.0 } else { floored };
    }
    Peaks::Found
}

/// Returns the largest magnitude in `x`, or 0 if `x` is empty.
// Upstream C: celt/mathops.h:celt_maxabs16
#[inline]
#[must_use]
pub(crate) fn maxabs16(x: &[f32]) -> f32 {
    // Integers order magnitudes as floats do, in any grouping, with every NaN above infinity.
    let mut max = 0i32;
    for v in x {
        max = max.max(v.abs().to_bits() as i32);
    }
    let max = f32::from_bits(max as u32);
    if max > 0.0 {
        return max;
    }
    let mut maxval: f32 = 0.0;
    let mut minval: f32 = 0.0;
    // Upstream's MAX16 and MIN16 pick `v` whenever the comparison fails, which decides NaN and
    // signed zeros.
    for &v in x {
        maxval = if maxval > v { maxval } else { v };
        minval = if minval < v { minval } else { v };
    }
    if maxval > -minval { maxval } else { -minval }
}

// C computes several of these functions in double precision, so they convert to `f64` for the same
// rounding.

// Upstream C: celt/mathops.h:celt_sqrt
#[inline]
#[must_use]
pub fn sqrt(x: f32) -> f32 {
    float::sqrt(f64::from(x)) as f32
}

/// Returns the number of bits `x` needs, zero for zero.
// Upstream C: celt/ecintrin.h:EC_ILOG
#[inline]
#[must_use]
pub(crate) fn ilog(x: u32) -> i32 {
    32 - x.leading_zeros() as i32
}

// Upstream C: celt/mathops.h:celt_rsqrt
#[inline]
#[must_use]
pub(crate) fn rsqrt(x: f32) -> f32 {
    1.0f32 / sqrt(x)
}

/// Computes `cos(x * pi / 2)` in double precision.
// Upstream C: celt/mathops.h:celt_cos_norm
#[inline]
#[must_use]
pub(crate) fn cos_norm(x: f32) -> f32 {
    float::cos(0.5 * f64::consts::PI * f64::from(x)) as f32
}

/// Computes estimated cosine values for `pi / 2 * x` using only terms with even exponents.
///
/// The polynomial has the degree 8. The quality extension depends on the exact
/// results, and `cos_norm` gives others.
// Upstream C: celt/mathops.h:celt_cos_norm2
#[inline]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[cfg(any(feature = "qext", feature = "osce", feature = "__internals"))]
#[must_use]
pub fn cos_norm2(x: f32) -> f32 {
    const COS_COEFF_A0: f32 = 9.999999403953552246093750000000e-01;
    const COS_COEFF_A2: f32 = -1.233698248863220214843750000000000;
    const COS_COEFF_A4: f32 = 2.536507546901702880859375000000e-01;
    const COS_COEFF_A6: f32 = -2.08106283098459243774414062500e-02;
    const COS_COEFF_A8: f32 = 8.581906440667808055877685546875e-04;

    // Restrict x to [-1, 3]
    let mut x = x - 4.0 * float::floorf(0.25 * (x + 1.0));
    // Negative sign for [1, 3]
    let output_sign: f32 = if x > 1.0 { -1.0 } else { 1.0 };
    // Restrict to [-1, 1]
    if x > 1.0 {
        x -= 2.0;
    }
    let x_norm_sq = x * x;
    output_sign
        * (COS_COEFF_A0
            + x_norm_sq
                * (COS_COEFF_A2
                    + x_norm_sq
                        * (COS_COEFF_A4 + x_norm_sq * (COS_COEFF_A6 + x_norm_sq * COS_COEFF_A8))))
}

/// Returns the natural logarithm, computed from [`log2`].
// Upstream C: celt/mathops.h:celt_log
#[cfg(feature = "osce")]
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub(crate) fn log(x: f32) -> f32 {
    log2(x) * 0.6931471805599453f32
}

// Upstream C: celt/mathops.h
#[inline]
#[must_use]
pub(crate) fn log10(x: f32) -> f32 {
    float::log10(f64::from(x)) as f32
}

/// Returns the base 2 logarithm, computed in double precision.
// Upstream C: celt/mathops.h:celt_log2
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub fn log2(x: f32) -> f32 {
    (1.442695040888963387_f64 * float::log(f64::from(x))) as f32
}

/// Returns 2 to the power of `x`, computed in double precision.
// Upstream C: celt/mathops.h:celt_exp2
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub fn exp2(x: f32) -> f32 {
    float::exp(0.6931471805599453094_f64 * f64::from(x)) as f32
}

/// Returns the median of the first 5 values.
// Upstream C: celt/celt_encoder.c:median_of_5
// Upstream C: celt/rate.c:median_of_5_val16
#[must_use]
pub(crate) fn median_of_5(x: &[f32]) -> f32 {
    let mut t0: f32;
    let mut t1: f32;

    let mut t3: f32;
    let mut t4: f32;
    let t2: f32 = x[2];
    if x[0] > x[1] {
        t0 = x[1];
        t1 = x[0];
    } else {
        t0 = x[0];
        t1 = x[1];
    }
    if x[3] > x[4] {
        t3 = x[4];
        t4 = x[3];
    } else {
        t3 = x[3];
        t4 = x[4];
    }
    if t0 > t3 {
        mem::swap(&mut t0, &mut t3);
        mem::swap(&mut t1, &mut t4);
    }
    if t2 > t1 {
        if t1 < t3 {
            if t2 < t3 { t2 } else { t3 }
        } else if t4 < t1 {
            t4
        } else {
            t1
        }
    } else if t2 < t3 {
        if t1 < t3 { t1 } else { t3 }
    } else if t2 < t4 {
        t2
    } else {
        t4
    }
}

/// Marks the branch that calls it as unlikely.
#[cold]
#[inline]
pub(crate) fn cold_path() {}

/// Returns the state after `seed` of a linear congruential generator.
// Upstream C: celt/bands.c:celt_lcg_rand
#[inline]
#[must_use]
pub(crate) fn lcg_rand(seed: u32) -> u32 {
    (1664525_u32).wrapping_mul(seed).wrapping_add(1013904223)
}

/// Divides `n` by `d`, which is not 0.
// Upstream C: celt/entcode.h:celt_udiv
#[inline]
#[must_use]
pub(crate) fn udiv(n: u32, d: u32) -> u32 {
    // Most 32-bit ARM targets have no division instruction.
    if cfg!(target_arch = "arm") {
        udiv_by_reciprocal(n, d)
    } else {
        n.wrapping_div(d)
    }
}

/// Divides `n` by a positive `d`.
// Upstream C: celt/entcode.h:celt_sudiv
#[inline]
#[must_use]
pub(crate) fn sudiv(n: i32, d: i32) -> i32 {
    debug_assert!(d > 0);
    if cfg!(target_arch = "arm") {
        sudiv_by_reciprocal(n, d)
    } else {
        n / d
    }
}

/// Divides `n` by `d`, with a multiplication if `d` is at most 256.
#[inline]
fn udiv_by_reciprocal(n: u32, d: u32) -> u32 {
    if !(1..=256).contains(&d) {
        return n / d;
    }
    let shift = d.trailing_zeros();
    let reciprocal = RECIPROCALS[(d >> shift >> 1) as usize];
    // This is the quotient or 1 less.
    let q = ((u64::from(reciprocal) * u64::from(n >> shift)) >> 32) as u32;
    q + u32::from(n - q * d >= d)
}

/// Divides `n` by a positive `d`, with a multiplication if `d` is at most 256.
#[inline]
fn sudiv_by_reciprocal(n: i32, d: i32) -> i32 {
    let q = udiv_by_reciprocal(n.unsigned_abs(), d as u32) as i32;
    if n < 0 { q.wrapping_neg() } else { q }
}

/// Result of 2^32 / (2 * i + 1) rounded down, except for `i = 0`, which has `u32::MAX`.
// Upstream C: celt/entcode.c:SMALL_DIV_TABLE
static RECIPROCALS: [u32; 129] = {
    let mut table = [u32::MAX; 129];
    let mut i = 1;
    while i < table.len() {
        table[i] = ((1 << 32) / (2 * i as u64 + 1)) as u32;
        i += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::mem;

    use super::{maxabs16, sudiv_by_reciprocal, udiv_by_reciprocal};

    #[test]
    fn division_by_reciprocal_is_exact() {
        for d in 1..=600 {
            let max = u32::MAX / d;
            let quotients = (0..=max.min(1000))
                .chain(max.saturating_sub(1000)..=max)
                .chain((0..32).map(|bit| 1 << bit).filter(|&q| q <= max));
            for q in quotients {
                // The quotient changes at the multiples of the divisor.
                let first = q * d;
                let last = first.saturating_add(d - 1);
                assert_eq!(udiv_by_reciprocal(first, d), q, "{first} / {d}");
                assert_eq!(udiv_by_reciprocal(last, d), q, "{last} / {d}");
            }
        }
        for d in [1 << 31, u32::MAX] {
            assert_eq!(udiv_by_reciprocal(u32::MAX, d), 1);
        }
    }

    #[test]
    fn signed_division_by_reciprocal_is_exact() {
        for d in (1..=600).chain([i32::MAX]) {
            for n in [
                i32::MIN,
                i32::MIN + 1,
                -d - 1,
                -d,
                1 - d,
                -1,
                0,
                1,
                d,
                i32::MAX,
            ] {
                assert_eq!(sudiv_by_reciprocal(n, d), n / d, "{n} / {d}");
            }
        }
    }

    #[test]
    fn maxabs16_matches_upstream_macros_on_special_values() {
        fn upstream(x: &[f32]) -> f32 {
            let (mut max, mut min) = (0.0f32, 0.0f32);
            for &v in x {
                max = if max > v { max } else { v };
                min = if min < v { min } else { v };
            }
            if max > -min { max } else { -min }
        }

        let mut x: Vec<f32> = (0..37).map(|i| (i * 7 % 11) as f32 - 6.0).collect();
        assert_eq!(maxabs16(&x), 6.0);
        for special in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -9.0] {
            for i in 0..x.len() {
                let old = mem::replace(&mut x[i], special);
                assert_eq!(maxabs16(&x).to_bits(), upstream(&x).to_bits());
                x[i] = old;
            }
        }
        for x in [&[0.0, -0.0][..], &[-0.0, 0.0], &[]] {
            assert_eq!(maxabs16(x).to_bits(), upstream(x).to_bits());
        }
    }
}
