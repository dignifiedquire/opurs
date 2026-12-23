//! Fixed-point and floating-point math operations.
//!
//! Upstream C: `celt/mathops.c`
//! Upstream C: `celt/bands.c`
//! Upstream C: `celt/entcode.h`

use std::{f32::consts::PI, f64, mem};

/// Upstream C: celt/arch.h:EPSILON
pub(crate) const EPSILON: f32 = 1e-15;
/// Upstream C: celt/arch.h:VERY_SMALL
pub(crate) const VERY_SMALL: f32 = 1e-30;
/// Upstream C: celt/arch.h:Q15ONE
pub(crate) const Q15ONE: f32 = 1.0;

/// Upstream C: celt/mathops.h:cA
const C_A: f32 = 0.43157974f32;
/// Upstream C: celt/mathops.h:cB
const C_B: f32 = 0.678_484_f32;
/// Upstream C: celt/mathops.h:cC
const C_C: f32 = 0.08595542f32;
/// Upstream C: celt/mathops.h:cE
const C_E: f32 = PI / 2_f32;

/// Upstream C: celt/mathops.h:fast_atan2f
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

/// Arctangent approximation normalized to return `(2/pi)*atan(x)` for x in [0, 1].
/// Uses a 15th-order Remez polynomial (odd powers only).
///
/// Upstream C: celt/mathops.h:celt_atan_norm (new in 1.6.1)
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

/// Arctangent of y/x for positive y, x, normalized to return `(2/pi)*atan2(y,x)`.
/// Result is in [0, 1].
///
/// Upstream C: celt/mathops.h:celt_atan2p_norm (new in 1.6.1)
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

/// Upstream C: celt/mathops.h:celt_maxabs16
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

// the functions below are analogous to the macros defined in mathops.h header.
// importantly, some of them do conversion to f64 before doing the operation, to make sure the results will match the original implementation.
// it uses the f64 math functions because they are more portable, so we are stuck with them too if we want reproducible bitcode.

/// Upstream C: celt/mathops.h:celt_sqrt
#[inline]
#[must_use]
pub fn sqrt(x: f32) -> f32 {
    f64::from(x).sqrt() as f32
}

/// Returns the number of bits `x` needs, zero for zero.
///
/// Upstream C: celt/ecintrin.h:EC_ILOG
#[inline]
#[must_use]
pub(crate) fn ilog(x: u32) -> i32 {
    32 - x.leading_zeros() as i32
}

/// Upstream C: celt/mathops.h:celt_rsqrt
#[inline]
#[must_use]
pub(crate) fn rsqrt(x: f32) -> f32 {
    1.0f32 / sqrt(x)
}

///
/// C definition: `((float)cos((.5f*PI)*(x)))` where PI is a double literal.
/// In C, `.5f * PI` promotes to double (since PI is 3.1415926535897931, a double),
/// then `* x` also promotes x to double. So the entire argument is computed in f64.
/// Upstream C: celt/mathops.h:celt_cos_norm
#[inline]
#[must_use]
pub(crate) fn cos_norm(x: f32) -> f32 {
    (0.5 * f64::consts::PI * f64::from(x)).cos() as f32
}

/// Polynomial approximation of cos(PI/2 * x) using only even-powered terms.
///
/// This is NOT the same as `cos_norm` — it uses a Lolremez polynomial
/// approximation that must match the C reference exactly for QEXT bit-exactness.
///
/// Upstream C: celt/mathops.h:celt_cos_norm2
#[inline]
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[cfg(any(feature = "qext", feature = "osce", feature = "internals"))]
#[must_use]
pub fn cos_norm2(x: f32) -> f32 {
    const COS_COEFF_A0: f32 = 9.999999403953552246093750000000e-01;
    const COS_COEFF_A2: f32 = -1.233698248863220214843750000000000;
    const COS_COEFF_A4: f32 = 2.536507546901702880859375000000e-01;
    const COS_COEFF_A6: f32 = -2.08106283098459243774414062500e-02;
    const COS_COEFF_A8: f32 = 8.581906440667808055877685546875e-04;

    // Restrict x to [-1, 3]
    let mut x = x - 4.0 * (0.25 * (x + 1.0)).floor();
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

///
/// Computed as `log2(x) * 0.6931471805599453f`, as C does.
/// Upstream C: celt/mathops.h:celt_log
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

/// Upstream C: celt/mathops.h
#[inline]
#[must_use]
pub(crate) fn log10(x: f32) -> f32 {
    f64::from(x).log10() as f32
}

///
/// We match the default non-FLOAT_APPROX float path:
/// `((float)(1.442695040888963387*log(x)))`.
/// Upstream C: celt/mathops.h:celt_log2
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub fn log2(x: f32) -> f32 {
    (1.442695040888963387_f64 * f64::from(x).ln()) as f32
}

///
/// We match the default non-FLOAT_APPROX float path:
/// `((float)exp(0.6931471805599453094*(x)))`.
/// Upstream C: celt/mathops.h:celt_exp2
#[inline]
#[allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "keeps the C literals"
)]
#[must_use]
pub fn exp2(x: f32) -> f32 {
    (0.6931471805599453094_f64 * f64::from(x)).exp() as f32
}

/// Returns the median of the first 5 values.
///
/// Upstream C: celt/celt_encoder.c:median_of_5
/// Upstream C: celt/rate.c:median_of_5_val16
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

/// Upstream C: celt/bands.c:celt_lcg_rand
#[inline]
#[must_use]
pub(crate) fn lcg_rand(seed: u32) -> u32 {
    (1664525_u32).wrapping_mul(seed).wrapping_add(1013904223)
}

/// Upstream C: celt/entcode.h:celt_udiv
#[inline]
#[must_use]
pub(crate) fn celt_udiv(n: u32, d: u32) -> u32 {
    n.wrapping_div(d)
}

/// Upstream C: celt/entcode.h:celt_sudiv
#[inline]
#[must_use]
pub(crate) fn celt_sudiv(n: i32, d: i32) -> i32 {
    n / d
}

#[cfg(test)]
mod tests {
    use std::mem;

    use super::maxabs16;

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
