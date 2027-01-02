//! Rotation and scaling of the PVQ vectors in fixed point.
// Upstream C: `celt/vq.c`

use super::{
    EPSILON, NORM_SHIFT, Q15ONE,
    math::{
        cos_norm, ilog2, mult16_16, mult16_16_q15, mult16_32_q15, mult32_32_q31, pshr32, rcp,
        rsqrt_norm, rsqrt_norm32, vshr32,
    },
};
use crate::celt::{bands::Spread, math::udiv, vq::Rotation};

/// Shifts left. Undoes [`norm_scaledown`], except for the bits that it dropped.
// Upstream C: celt/vq.c:norm_scaleup
#[inline]
fn norm_scaleup(x: &mut [i32], shift: i32) {
    for x in x {
        *x <<= shift;
    }
}

/// Shifts right, and rounds to nearest.
///
/// Normalized coefficients shifted by `NORM_SHIFT - 14` are in Q14, for products of 16 bits.
// Upstream C: celt/vq.c:norm_scaledown
#[inline]
fn norm_scaledown(x: &mut [i32], shift: i32) {
    for x in x {
        *x = pshr32(*x, shift);
    }
}

/// Returns the inner product of two vectors in Q14, in Q28.
// Upstream C: celt/vq.c:celt_inner_prod_norm
#[inline]
#[must_use]
pub fn inner_prod_norm(x: &[i32], y: &[i32]) -> i32 {
    x.iter().zip(&y[..x.len()]).map(|(&x, &y)| x * y).sum()
}

/// Returns the inner product of two vectors of normalized coefficients, in Q28.
// Upstream C: celt/vq.c:celt_inner_prod_norm_shift
#[inline]
#[must_use]
pub fn inner_prod_norm_shift(x: &[i32], y: &[i32]) -> i32 {
    let product = |(&x, &y): (&i32, &i32)| i64::from(x) * i64::from(y);
    let sum: i64 = x.iter().zip(&y[..x.len()]).map(product).sum();
    (sum >> (2 * (NORM_SHIFT - 14))) as i32
}

/// Returns `c * x + s * y` for a rotation of Q14 numbers, with its coefficients in Q15.
#[inline]
fn rotate(c: i16, x: i32, s: i16, y: i32) -> i32 {
    i32::from(pshr32(mult16_16(c, x as i16) + mult16_16(s, y as i16), 15) as i16)
}

/// Rotates pairs of Q14 values `stride` apart, from the first to the last one and back.
// Upstream C: celt/vq.c:exp_rotation1
fn exp_rotation1(x: &mut [i32], stride: usize, c: i16, s: i16) {
    let ms = s.wrapping_neg();
    if stride == 1 {
        exp_rotation1_stride1(x, c, s, ms);
        return;
    }
    debug_assert!(2 * stride <= x.len());
    // Values `stride` apart form chains that do not affect each other. The loops follow one chain
    // at a time, so the value a step passes on stays in a register.
    for start in 0..stride {
        // Forward pass
        let mut i = start;
        let mut x1 = x[i];
        while i + stride < x.len() {
            let x2 = x[i + stride];
            x[i] = rotate(c, x1, ms, x2);
            x1 = rotate(c, x2, s, x1);
            i += stride;
        }
        x[i] = x1;
        // Backward pass, without the last value of the chain
        i -= stride;
        let mut x2 = x[i];
        while i >= stride {
            let x1 = x[i - stride];
            x[i] = rotate(c, x2, s, x1);
            x2 = rotate(c, x1, ms, x2);
            i -= stride;
        }
        x[i] = x2;
    }
}

/// Runs `exp_rotation1` with a stride of 1.
// Every step reads a value of the previous one. Keeping it in a register spares a round trip
// through memory.
#[inline]
fn exp_rotation1_stride1(x: &mut [i32], c: i16, s: i16, ms: i16) {
    let len = x.len();
    if len < 2 {
        return;
    }
    // Forward pass: step i writes x[i] for good and x[i + 1] for step i + 1 to read.
    let mut x1 = x[0];
    for i in 0..len - 1 {
        let x2 = x[i + 1];
        x[i] = rotate(c, x1, ms, x2);
        x1 = rotate(c, x2, s, x1);
    }
    x[len - 1] = x1;
    // Backward pass: step i writes x[i + 1] for good and x[i] for step i - 1 to read.
    if len < 3 {
        return;
    }
    let mut x2 = x[len - 2];
    for i in (0..len - 2).rev() {
        let x1 = x[i];
        x[i + 1] = rotate(c, x2, s, x1);
        x2 = rotate(c, x1, ms, x2);
    }
    x[0] = x2;
}

/// Spreads the energy of a band over its bins, or undoes that.
///
/// `stride` is the number of short blocks, and each one is rotated on its own.
/// A band with at least half as many pulses `k` as bins stays unchanged.
// Upstream C: celt/vq.c:exp_rotation
#[inline]
pub fn exp_rotation(x: &mut [i32], rotation: Rotation, stride: usize, k: i32, spread: Spread) {
    let mut stride2 = 0;
    let n = x.len() as i32;
    if 2 * k >= n {
        return;
    }
    let factor = match spread {
        Spread::None => return,
        Spread::Light => 15,
        Spread::Normal => 10,
        Spread::Aggressive => 5,
    };
    let gain = mult32_32_q31(mult16_16(Q15ONE, n as i16), rcp(n + factor * k)) as i16;
    let theta = mult16_16_q15(gain, gain) >> 1;
    let c = cos_norm(theta);
    let s = cos_norm(i32::from(Q15ONE) - theta);
    let len = x.len();
    if len >= 8 * stride {
        stride2 = 1;
        // Equivalent to rounding `sqrt(len / stride)`.
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let len = udiv(len as u32, stride as u32) as usize;
    for i in 0..stride {
        let sub = &mut x[i * len..][..len];
        // C scales in `exp_rotation1`. Between two rotations, that changes nothing.
        norm_scaledown(sub, NORM_SHIFT - 14);
        if rotation == Rotation::Inverse {
            if stride2 != 0 {
                exp_rotation1(sub, stride2, s, c);
            }
            exp_rotation1(sub, 1, c, s);
        } else {
            exp_rotation1(sub, 1, c, s.wrapping_neg());
            if stride2 != 0 {
                exp_rotation1(sub, stride2, s, c.wrapping_neg());
            }
        }
        norm_scaleup(sub, NORM_SHIFT - 14);
    }
}

/// Normalizes the decoded integer PVQ codeword `iy` to a norm of `gain`, a Q31 number.
///
/// `ryy` is the energy of `iy`, and `x` receives the result.
// Upstream C: celt/vq.c:normalise_residual
#[inline]
pub fn normalise_residual(iy: &[i32], x: &mut [i32], ryy: i32, gain: i32) {
    let k = ilog2(ryy) >> 1;
    let t = vshr32(ryy, 2 * (k - 7) - 15);
    let g = mult32_32_q31(rsqrt_norm32(t), gain);
    let iy = &iy[..x.len()];
    for (x, &iy) in x.iter_mut().zip(iy) {
        *x = vshr32(mult16_32_q15(iy as i16, g), k + 15 - NORM_SHIFT);
    }
}

/// Scales `x` to a norm of `gain`, a Q31 number.
///
/// The norm of `x` must be less than 2.8, or the sum of the squares overflows.
// Upstream C: celt/vq.c:renormalise_vector
#[inline]
pub fn renormalise_vector(x: &mut [i32], gain: i32) {
    norm_scaledown(x, NORM_SHIFT - 14);
    let e = EPSILON + inner_prod_norm(x, x);
    let k = ilog2(e) >> 1;
    let t = vshr32(e, 2 * (k - 7));
    let g = mult32_32_q31(i32::from(rsqrt_norm(t)), gain) as i16;
    for x in &mut *x {
        *x = i32::from(pshr32(mult16_16(g, *x as i16), k + 15 - 14) as i16);
    }
    norm_scaleup(x, NORM_SHIFT - 14);
}
