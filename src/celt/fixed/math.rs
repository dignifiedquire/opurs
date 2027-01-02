//! Fixed-point products, shifts and approximations.
//!
//! Each function takes and returns values in a fixed format, where Qn is a
//! number times 2^n. Outside of the stated range, sums of 16 bits wrap as in C,
//! and sums of 32 bits can overflow.
// Upstream C: `celt/fixed_generic.h`
// Upstream C: `celt/mathops.c`, `celt/mathops.h`

use super::{DB_SHIFT, FAST_INT64};

/// Converts a constant to a number with `bits` fractional bits.
///
/// A constant with the suffix `f` in C must be rounded first, as in `0.7f32 as f64`.
// Upstream C: celt/fixed_generic.h:QCONST16
#[must_use]
pub const fn qconst16(x: f64, bits: u32) -> i16 {
    (0.5 + x * (1i32 << bits) as f64) as i16
}

/// Converts a constant to a number with `bits` fractional bits, as [`qconst16`] does.
// Upstream C: celt/fixed_generic.h:QCONST32
#[must_use]
pub const fn qconst32(x: f64, bits: u32) -> i32 {
    (0.5 + x * (1i64 << bits) as f64) as i32
}

/// Converts a constant to a log gain, as [`qconst16`] does.
// Upstream C: celt/fixed_generic.h:GCONST
#[must_use]
pub const fn gconst(x: f64) -> i32 {
    qconst32(x, DB_SHIFT as u32)
}

/// Shifts right, and rounds to nearest.
// Upstream C: celt/fixed_generic.h:PSHR32
#[inline]
#[must_use]
pub fn pshr32(a: i32, shift: i32) -> i32 {
    (a + ((1 << shift) >> 1)) >> shift
}

/// Shifts right, rounds to nearest, and ignores an overflow of the rounding.
// Upstream C: celt/fixed_generic.h:PSHR32_ovflw
#[inline]
#[must_use]
pub fn pshr32_wrapping(a: i32, shift: i32) -> i32 {
    a.wrapping_add((1 << shift) >> 1) >> shift
}

/// Shifts right, or left if `shift` is negative.
// Upstream C: celt/fixed_generic.h:VSHR32
#[inline]
#[must_use]
pub fn vshr32(a: i32, shift: i32) -> i32 {
    if shift > 0 { a >> shift } else { a << -shift }
}

/// Shifts right, rounds to nearest, and limits the result to `-32767..=32767`.
// Upstream C: celt/fixed_generic.h:SROUND16
#[inline]
#[must_use]
pub fn sround16(a: i32, shift: i32) -> i16 {
    pshr32(a, shift).clamp(-32767, 32767) as i16
}

// Upstream C: celt/fixed_generic.h:MULT16_16
#[inline]
#[must_use]
pub fn mult16_16(a: i16, b: i16) -> i32 {
    i32::from(a) * i32::from(b)
}

/// Multiplies, and shifts right by 14 bits.
// Upstream C: celt/fixed_generic.h:MULT16_16_Q14
#[inline]
#[must_use]
pub fn mult16_16_q14(a: i16, b: i16) -> i32 {
    mult16_16(a, b) >> 14
}

/// Multiplies, and shifts right by 15 bits.
// Upstream C: celt/fixed_generic.h:MULT16_16_Q15
#[inline]
#[must_use]
pub fn mult16_16_q15(a: i16, b: i16) -> i32 {
    mult16_16(a, b) >> 15
}

/// Multiplies, shifts right by 15 bits, and rounds to nearest.
// Upstream C: celt/fixed_generic.h:MULT16_16_P15
#[inline]
#[must_use]
pub fn mult16_16_p15(a: i16, b: i16) -> i32 {
    (16384 + mult16_16(a, b)) >> 15
}

/// Multiplies, and shifts right by 15 bits.
// Upstream C: celt/fixed_generic.h:MULT16_32_Q15
#[inline]
#[must_use]
pub fn mult16_32_q15(a: i16, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 15) as i32
}

/// Adds `b * c`, shifted right by 15 bits. `c` must fit in 31 bits.
// Upstream C: celt/fixed_generic.h:MAC16_32_Q15
#[inline]
#[must_use]
pub fn mac16_32_q15(a: i32, b: i16, c: i32) -> i32 {
    a + (mult16_16(b, (c >> 15) as i16) + (mult16_16(b, (c & 0x7fff) as i16) >> 15))
}

/// Multiplies, and shifts right by 16 bits.
// Upstream C: celt/fixed_generic.h:MULT16_32_Q16
#[inline]
#[must_use]
pub fn mult16_32_q16(a: i16, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// Multiplies, shifts right by 16 bits, and rounds to nearest.
// Upstream C: celt/fixed_generic.h:MULT16_32_P16
#[inline]
#[must_use]
pub fn mult16_32_p16(a: i16, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b) + 32768) >> 16) as i32
}

/// Multiplies, and shifts right by 16 bits.
// Upstream C: celt/fixed_generic.h:MULT32_32_Q16
#[inline]
#[must_use]
pub fn mult32_32_q16(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// Multiplies, and shifts right by 31 bits.
///
/// Without [`FAST_INT64`], the result is up to 3 smaller.
// Upstream C: celt/fixed_generic.h:MULT32_32_Q31
#[inline]
#[must_use]
pub fn mult32_32_q31(a: i32, b: i32) -> i32 {
    if FAST_INT64 {
        return ((i64::from(a) * i64::from(b)) >> 31) as i32;
    }
    let (a_high, b_high) = ((a >> 16) as i16, (b >> 16) as i16);
    (mult16_16(a_high, b_high) << 1)
        + ((i32::from(a_high) * i32::from(b as u16)) >> 15)
        + ((i32::from(b_high) * i32::from(a as u16)) >> 15)
}

/// Returns the largest absolute value, or 0 without samples.
// Upstream C: celt/mathops.h:celt_maxabs16
#[inline]
#[must_use]
pub fn maxabs16(x: &[i16]) -> i32 {
    let (min, max) = x
        .iter()
        .fold((0, 0), |(min, max), &x| (x.min(min), x.max(max)));
    i32::from(max).max(-i32::from(min))
}

/// Returns the largest absolute value, or 0 without samples.
// Upstream C: celt/mathops.h:celt_maxabs32
#[inline]
#[must_use]
pub fn maxabs32(x: &[i32]) -> i32 {
    let (min, max) = x
        .iter()
        .fold((0, 0), |(min, max), &x| (x.min(min), x.max(max)));
    max.max(-min)
}

/// Returns the integer base-2 logarithm of a positive number.
// Upstream C: celt/mathops.h:celt_ilog2
#[inline]
#[must_use]
pub fn ilog2(x: i32) -> i32 {
    31 - x.leading_zeros() as i32
}

/// Returns the integer base-2 logarithm, or 0 for 0 and negative numbers.
// Upstream C: celt/mathops.h:celt_zlog2
#[inline]
#[must_use]
pub fn zlog2(x: i32) -> i32 {
    if x <= 0 { 0 } else { ilog2(x) }
}

/// Approximates `a / b` in Q29, for numbers of the same format.
// Upstream C: celt/mathops.c:frac_div32_q29
#[must_use]
pub fn frac_div32_q29(a: i32, b: i32) -> i32 {
    let shift = ilog2(b) - 29;
    let a = vshr32(a, shift);
    let b = vshr32(b, shift);
    // 16-bit reciprocal
    let rcp = pshr32(rcp(pshr32(b, 16)), 3) as i16;
    let result = mult16_32_q15(rcp, a);
    let rem = pshr32(a, 2) - mult32_32_q31(result, b);
    result + (mult16_32_q15(rcp, rem) << 2)
}

/// Approximates `a / b` in Q31, for numbers of the same format, and limits it to -1 and 1.
// Upstream C: celt/mathops.c:frac_div32
#[must_use]
pub fn frac_div32(a: i32, b: i32) -> i32 {
    let result = frac_div32_q29(a, b);
    if result >= 1 << 29 {
        i32::MAX
    } else if result <= -(1 << 29) {
        -i32::MAX
    } else {
        result << 2
    }
}

/// Evaluates a polynomial of `x` in Q15, with the coefficient of `x^0` first and sums that wrap.
#[inline]
fn polynomial<const N: usize>(x: i16, coefs: &[i16; N]) -> i16 {
    let tail = |sum, &coef: &i16| coef.wrapping_add(mult16_16_q15(x, sum) as i16);
    coefs.iter().rev().fold(0, tail)
}

/// Approximates the reciprocal square root of a Q16 number in the range `0.25..1`, in Q14.
// Upstream C: celt/mathops.c:celt_rsqrt_norm
#[must_use]
pub fn rsqrt_norm(x: i32) -> i16 {
    // Range of n is [-16384,32767] ([-0.5,1) in Q15).
    let n = (x - 32768) as i16;
    // Get a rough initial guess for the root.
    // The optimal minimax quadratic approximation (using relative error) is
    //  r = 1.437799046117536+n*(-0.823394375837328+n*0.4096419668459485).
    // Coefficients here, and the final result r, are Q14.
    let r = polynomial(n, &[23557, -13490, 6713]);
    // We want y = x*r*r-1 in Q15, but x is 32-bit Q16 and r is Q14.
    // We can compute the result from n and r using Q15 multiplies with some
    //  adjustment, carefully done to avoid overflow.
    // Range of y is [-1564,1594].
    let r2 = mult16_16_q15(r, r) as i16;
    let y = (mult16_16_q15(r2, n) as i16)
        .wrapping_add(r2)
        .wrapping_sub(16384)
        << 1;
    // Apply a 2nd-order Householder iteration: r += r*y*(y*0.375-0.5).
    // This yields the Q14 reciprocal square root of the Q16 x, with a maximum
    //  relative error of 1.04956E-4, a (relative) RMSE of 2.80979E-5, and a
    //  peak absolute error of 2.26591/16384.
    let factor = (mult16_16_q15(y, 12288) as i16).wrapping_sub(16384);
    let step = mult16_16_q15(y, factor) as i16;
    r.wrapping_add(mult16_16_q15(r, step) as i16)
}

/// Approximates the reciprocal square root of a Q31 number in the range `0.25..1`, in Q29.
// Upstream C: celt/mathops.c:celt_rsqrt_norm32
#[must_use]
pub fn rsqrt_norm32(x: i32) -> i32 {
    // Use the first-order Newton-Raphson method to refine the root estimate.
    // r = r * (1.5 - 0.5*x*r*r)
    let r_q29 = i32::from(rsqrt_norm(x >> 15)) << 15;
    let tmp = mult32_32_q31(r_q29, r_q29);
    let tmp = mult32_32_q31(1 << 30, tmp);
    let tmp = mult32_32_q31(x, tmp);
    mult32_32_q31(r_q29, 201_326_592 /* Q27 */ - tmp) << 4
}

/// Approximates the square root of a Qn number that is not negative, in Q`n / 2`.
// Upstream C: celt/mathops.c:celt_sqrt
#[must_use]
pub fn sqrt(x: i32) -> i32 {
    // These coeffs are optimized in fixed-point to minimize both RMS and max error
    // of sqrt(x) over .25<x<1 without exceeding 32767.
    // The RMS error is 3.4e-5 and the max is 8.2e-5.
    const C0: i32 = 23171;
    const C: [i16; 5] = [11574, -2901, 1592, -1002, 336];
    if x == 0 {
        return 0;
    } else if x >= 1 << 30 {
        return 32767;
    }
    let k = (ilog2(x) >> 1) - 7;
    let n = (vshr32(x, 2 * k) - 32768) as i16;
    let rt = C0 + mult16_16_q15(n, polynomial(n, &C));
    vshr32(rt, 7 - k)
}

/// Approximates the square root of a Qn number that is not negative, in Q`n / 2 + 16`.
// Upstream C: celt/mathops.c:celt_sqrt32
#[must_use]
pub fn sqrt32(x: i32) -> i32 {
    if x == 0 {
        return 0;
    } else if x >= 1 << 30 {
        return i32::MAX;
    }
    let k = ilog2(x) >> 1;
    let x_frac = vshr32(x, 2 * (k - 14) - 1);
    let x_frac = mult32_32_q31(rsqrt_norm32(x_frac), x_frac);
    if k < 12 {
        pshr32(x_frac, 12 - k)
    } else {
        x_frac << (k - 12)
    }
}

// Upstream C: celt/mathops.c:_celt_cos_pi_2
#[inline]
fn cos_pi_2(x: i16) -> i16 {
    const L1: i32 = 32767;
    const L2: i32 = -7651;
    const L3: i32 = 8277;
    const L4: i16 = -626;
    let x2 = mult16_16_p15(x, x) as i16;
    let tmp = L3 + mult16_16_p15(L4, x2);
    let tmp = L2 + mult16_16_p15(x2, tmp as i16);
    let tmp = L1 - i32::from(x2) + mult16_16_p15(x2, tmp as i16);
    (tmp.min(32766) as i16).wrapping_add(1)
}

/// Approximates the cosine in Q15 of an angle, where `1 << 17` is a full circle.
// Upstream C: celt/mathops.c:celt_cos_norm
#[must_use]
pub fn cos_norm(x: i32) -> i16 {
    let x = x & 0x1ffff;
    let x = if x > 1 << 16 { (1 << 17) - x } else { x };
    match x {
        0 => 32767,
        0x8000 => 0,
        0x10000 => -32767,
        _ if x < 0x8000 => cos_pi_2(x as i16),
        _ => cos_pi_2((65536 - x) as i16).wrapping_neg(),
    }
}

/// Approximates the base-2 logarithm of a Q14 number that is not negative, in Q10.
// Upstream C: celt/mathops.h:celt_log2
#[inline]
#[must_use]
pub fn log2(x: i32) -> i16 {
    // -0.41509302963303146, 0.9609890551383969, -0.31836011537636605,
    //  0.15530808010959576, -0.08556153059057618
    const C: [i16; 5] = [-6801 + (1 << (13 - 10)), 15746, -5217, 2545, -1401];
    if x == 0 {
        return -32767;
    }
    let i = ilog2(x);
    let n = (vshr32(x, i - 15) - 32768 - 16384) as i16;
    let frac = polynomial(n, &C);
    (((i - 13) << 10) + (i32::from(frac) >> (14 - 10))) as i16
}

/// Approximates the base-2 logarithm of a Q14 number that is not negative, as a log gain.
// Upstream C: celt/mathops.h:celt_log2_db
#[inline]
#[must_use]
pub fn log2_db(x: i32) -> i32 {
    i32::from(log2(x)) << (DB_SHIFT - 10)
}

/// Approximates `2^x` in Q14, for a Q10 number in the range `0..=1`.
// Upstream C: celt/mathops.h:celt_exp2_frac
#[inline]
#[must_use]
pub fn exp2_frac(x: i16) -> i16 {
    // K0 = 1
    // K1 = log(2)
    // K2 = 3-4*log(2)
    // K3 = 3*log(2) - 2
    polynomial(x << 4, &[16383, 22804, 14819, 10204])
}

/// Approximates `2^x` in Q28, for a log gain in the range `0..=1`.
// Upstream C: celt/mathops.h:celt_exp2_db_frac
#[inline]
#[must_use]
pub fn exp2_db_frac(x: i32) -> i32 {
    i32::from(exp2_frac(pshr32(x, DB_SHIFT - 10) as i16)) << 14
}

/// Approximates `2^x` in Q16, for a Q10 number.
// Upstream C: celt/mathops.h:celt_exp2
#[inline]
#[must_use]
pub fn exp2(x: i16) -> i32 {
    let integer = x >> 10;
    if integer > 14 {
        return 0x7f00_0000;
    } else if integer < -15 {
        return 0;
    }
    let frac = exp2_frac(x - (integer << 10));
    vshr32(i32::from(frac), i32::from(-integer - 2))
}

/// Approximates `2^x` in Q16, for a log gain.
// Upstream C: celt/mathops.h:celt_exp2_db
#[inline]
#[must_use]
pub fn exp2_db(x: i32) -> i32 {
    exp2(pshr32(x, DB_SHIFT - 10) as i16)
}

/// Approximates `1 / (1 + x)` in Q15, for a Q15 number that is not negative.
// Upstream C: celt/mathops.c:celt_rcp_norm16
#[inline]
fn rcp_norm16(x: i16) -> i16 {
    // Start with a linear approximation:
    // r = 1.8823529411764706-0.9411764705882353*n.
    // The coefficients and the result are Q14 in the range [15420,30840].
    let r = polynomial(x, &[30840, -15420]);
    // Perform two Newton iterations:
    // r -= r*((r*n)+(r-1.Q15))
    //    = r*((r*n)+(r-1.Q15)).
    let step = |r: i16| {
        let error = (mult16_16_q15(r, x) as i16).wrapping_add(r.wrapping_add(-32768));
        mult16_16_q15(r, error) as i16
    };
    let r = r.wrapping_sub(step(r));
    // We subtract an extra 1 in the second iteration to avoid overflow. It also
    //  neatly compensates for truncation error in the rest of the process.
    r.wrapping_sub(step(r).wrapping_add(1))
}

/// Approximates the reciprocal of a Q31 number in the range `0.5..1`, in Q30.
// Upstream C: celt/mathops.c:celt_rcp_norm32
#[must_use]
pub fn rcp_norm32(x: i32) -> i32 {
    let r_q30 = i32::from(rcp_norm16(((x >> 15) - 32768) as i16)) << 16;
    // One step of the Newton method for f(r) = x - 1/r is r -= r*(r*x - 1).
    // The extra 1 avoids an overflow.
    let error = mult32_32_q31(r_q30, x) - (1 << 30);
    r_q30 - ((mult32_32_q31(error, r_q30) << 1) + 1)
}

/// Approximates the reciprocal of a positive Q15 number, in Q16.
// Upstream C: celt/mathops.c:celt_rcp
#[must_use]
pub fn rcp(x: i32) -> i32 {
    let i = ilog2(x);
    // Compute the reciprocal of a Q15 number in the range [0, 1).
    let r = rcp_norm16((vshr32(x, i - 15) - 32768) as i16);
    // r is now the Q15 solution to 2/(n+1), with a maximum relative error
    //  of 7.05346E-5, a (relative) RMSE of 2.14418E-5, and a peak absolute
    //  error of 1.24665/32768.
    vshr32(i32::from(r), i - 16)
}

/// Approximates `2 / pi` times the arctangent of a Q30 number in the range `-1..=1`, in Q30.
// Upstream C: celt/mathops.h:celt_atan_norm
#[inline]
#[must_use]
pub fn atan_norm(x: i32) -> i32 {
    const ATAN_2_OVER_PI: i32 = 1_367_130_551; // Q31
    // The coefficients of x^3 to x^15, in Q31 to Q37.
    const COEFS: [i32; 7] = [
        -715_791_936,
        857_391_616,
        -1_200_579_328,
        1_682_636_672,
        -1_985_085_440,
        1_583_306_112,
        -598_602_432,
    ];
    if x == 1 << 30 {
        return 1 << 29;
    }
    if x == -(1 << 30) {
        return -(1 << 29);
    }
    let x_q31 = x << 1;
    let x_sq_q30 = mult32_32_q31(x_q31, x);
    let tail = |sum, &coef: &i32| mult32_32_q31(x_sq_q30, coef + sum);
    let tmp = COEFS.iter().rev().fold(0, tail);
    mult32_32_q31(ATAN_2_OVER_PI, x + mult32_32_q31(x_q31, tmp))
}

/// Approximates `2 / pi * atan2(y, x)` in Q30, for numbers of the same format that are not negative.
///
/// Returns 0 if both are 0.
// Upstream C: celt/mathops.h:celt_atan2p_norm
#[inline]
#[must_use]
pub fn atan2p_norm(y: i32, x: i32) -> i32 {
    if y == 0 && x == 0 {
        0
    } else if y < x {
        atan_norm(frac_div32(y, x) >> 1)
    } else {
        (1 << 30) - atan_norm(frac_div32(x, y) >> 1)
    }
}
