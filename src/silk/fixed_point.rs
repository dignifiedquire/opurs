//! Fixed-point arithmetic.
//!
//! Upstream C: `silk/macros.h`
//! Upstream C: `silk/SigProc_FIX.h`
//! Upstream C: `silk/Inlines.h`
//! Upstream C: `silk/lin2log.c`
//! Upstream C: `silk/log2lin.c`
//! Upstream C: `silk/sigm_Q15.c`

pub(crate) const EC_CLZ0: i32 = 32;

/// max Order of the LPC analysis in schur() and k2a()
pub const SILK_MAX_ORDER_LPC: usize = 24;
pub(crate) const RAND_MULTIPLIER: i32 = 196314165;
pub(crate) const RAND_INCREMENT: i32 = 907633515;

const SIGM_LUT_SLOPE_Q10: [i32; 6] = [237, 153, 73, 30, 12, 7];
const SIGM_LUT_POS_Q15: [i32; 6] = [16384, 23955, 28861, 31213, 32178, 32548];
const SIGM_LUT_NEG_Q15: [i32; 6] = [16384, 8812, 3906, 1554, 589, 219];

/// Upstream C: silk/macros.h:silk_CLZ32
#[inline]
#[must_use]
pub(crate) fn silk_clz32(in32: i32) -> i32 {
    if in32 != 0 {
        32 - (EC_CLZ0 - (in32.leading_zeros() as i32))
    } else {
        32
    }
}

///
/// (a32 * (opus_int32)((opus_int16)(b32))) >> 16 output have to be 32bit int
/// Upstream C: silk/macros.h:silk_SMULWB
#[inline]
#[must_use]
pub(crate) fn silk_smulwb(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32 as i16)) >> 16) as i32
}

///
/// a32 + (b32 * (opus_int32)((opus_int16)(c32))) >> 16 output have to be 32bit int
/// Upstream C: silk/macros.h:silk_SMLAWB
#[inline]
#[must_use]
pub(crate) fn silk_smlawb(a32: i32, b32: i32, c32: i32) -> i32 {
    (i64::from(a32) + ((i64::from(b32) * i64::from(c32 as i16)) >> 16)) as i32
}

///
/// (opus_int32)((opus_int16)(a3))) * (opus_int32)((opus_int16)(b32)) output have to be 32bit int
/// Upstream C: silk/macros.h:silk_SMULBB
#[inline]
#[must_use]
pub(crate) fn silk_smulbb(a32: i32, b32: i32) -> i32 {
    i32::from(a32 as i16) * i32::from(b32 as i16)
}

///
/// a32 + (b32 * (opus_int32)((opus_int16)(c32))) >> 16 output have to be 32bit int
/// Upstream C: silk/macros.h:silk_SMULWW
#[inline]
#[must_use]
pub(crate) fn silk_smulww(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32)) >> 16) as i32
}

///
/// Rotate a32 right by 'rot' bits. Negative rot values result in rotating left. Output is 32bit int.
///
/// Note: contemporary compilers recognize the c expression below and
/// compile it into a 'ror' instruction if available. No need for OPUS_INLINE ASM!
/// Upstream C: silk/SigProc_FIX.h:silk_ROR32
#[inline]
#[must_use]
pub(crate) fn silk_ror32(a32: i32, rot: i32) -> i32 {
    let x: u32 = a32 as u32;
    let r: u32 = rot as u32;
    let m: u32 = -rot as u32;
    if rot == 0 {
        a32
    } else if rot < 0 {
        (x << m | x >> (32u32).wrapping_sub(m)) as i32
    } else {
        (x << (32u32).wrapping_sub(r) | x >> r) as i32
    }
}

/// Upstream C: silk/SigProc_FIX.h:silk_SMULTT
#[inline]
#[must_use]
pub(crate) fn silk_smultt(a32: i32, b32: i32) -> i32 {
    (a32 >> 16) * (b32 >> 16)
}

/// Upstream C: silk/SigProc_FIX.h:silk_SAT16
#[inline]
#[must_use]
pub(crate) fn silk_sat16(a: i32) -> i32 {
    if a > i32::from(i16::MAX) {
        i32::from(i16::MAX)
    } else if a < i32::from(i16::MIN) {
        i32::from(i16::MIN)
    } else {
        a
    }
}

///
/// saturates before shifting
/// Upstream C: silk/SigProc_FIX.h:silk_LSHIFT_SAT32
#[inline]
#[must_use]
pub(crate) fn silk_lshift_sat32(a: i32, shift: i32) -> i32 {
    silk_limit(a, i32::MIN >> shift, i32::MAX >> shift) << shift
}

/// Upstream C: silk/SigProc_FIX.h:silk_RSHIFT_ROUND
#[inline]
#[must_use]
pub(crate) fn silk_rshift_round(a: i32, shift: i32) -> i32 {
    if shift == 1 {
        ((a) >> 1) + ((a) & 1)
    } else {
        (((a) >> ((shift) - 1)) + 1) >> 1
    }
}

/// Upstream C: silk/SigProc_FIX.h:silk_RSHIFT_ROUND64
#[inline]
#[must_use]
pub(crate) fn silk_rshift_round64(a: i64, shift: i32) -> i64 {
    if shift == 1 {
        ((a) >> 1) + ((a) & 1)
    } else {
        (((a) >> ((shift) - 1)) + 1) >> 1
    }
}

/// Converts an `f64` constant to fixed point.
macro_rules! SILK_FIX_CONST {
    ($c:expr, $Q:expr) => {
        ($c * (1i64 << $Q) as f64 + 0.5f64) as i32
    };
}

pub(crate) use SILK_FIX_CONST;

/// Upstream C: silk/SigProc_FIX.h:silk_LIMIT
#[inline]
pub(crate) fn silk_limit<T: Ord>(a: T, limit1: T, limit2: T) -> T {
    if limit1 > limit2 {
        if a > limit1 {
            limit1
        } else if a < limit2 {
            limit2
        } else {
            a
        }
    } else if a > limit2 {
        limit2
    } else if a < limit1 {
        limit1
    } else {
        a
    }
}

///
/// PSEUDO-RANDOM GENERATOR
///
/// Make sure to store the result as the seed for the next call (also in between
/// frames), otherwise the result won't be random at all. When only using some of the
/// bits, take the most significant bits by right-shifting.
/// Upstream C: silk/SigProc_FIX.h:silk_RAND
#[inline]
#[must_use]
pub(crate) fn silk_rand(seed: i32) -> i32 {
    seed.wrapping_mul(RAND_MULTIPLIER)
        .wrapping_add(RAND_INCREMENT)
}

/// Upstream C: silk/SigProc_FIX.h:silk_SMMUL
#[inline]
#[must_use]
pub(crate) fn silk_smmul(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32)) >> 32) as i32
}

///
/// get number of leading zeros and fractional part (the bits right after the leading one
/// Upstream C: silk/Inlines.h:silk_CLZ_FRAC
#[inline]
pub(crate) fn silk_clz_frac(in_0: i32, lz: &mut i32, frac_q7: &mut i32) {
    let lzeros: i32 = silk_clz32(in_0);
    *lz = lzeros;
    *frac_q7 = silk_ror32(in_0, 24 - lzeros) & 0x7f;
}

///
///  Approximation of square root
///  Accuracy: < +/- 10%  for output values > 15
///            < +/- 2.5% for output values > 120
/// Upstream C: silk/Inlines.h:silk_SQRT_APPROX
#[inline]
#[must_use]
pub(crate) fn silk_sqrt_approx(x: i32) -> i32 {
    let mut y: i32;
    let mut lz: i32 = 0;
    let mut frac_q7: i32 = 0;
    if x <= 0 {
        return 0;
    }
    silk_clz_frac(x, &mut lz, &mut frac_q7);
    if lz & 1 != 0 {
        y = 32768;
    } else {
        y = 46214;
    }
    y >>= lz >> 1;
    y = (i64::from(y)
        + ((i64::from(y) * i64::from((213 * i32::from(frac_q7 as i16)) as i16)) >> 16))
        as i32;
    y
}

///
/// Divide two int32 values and return result as int32 in a given Q-domain
/// Upstream C: silk/Inlines.h:silk_DIV32_varQ
#[inline]
#[must_use]
pub(crate) fn silk_div32_varq(a32: i32, b32: i32, qres: i32) -> i32 {
    let mut a32_nrm: i32;

    let mut result: i32;
    let a_headrm: i32 = silk_clz32(if a32 > 0 { a32 } else { -a32 }) - 1;
    a32_nrm = ((a32 as u32) << a_headrm) as i32;
    let b_headrm: i32 = silk_clz32(if b32 > 0 { b32 } else { -b32 }) - 1;
    let b32_nrm: i32 = ((b32 as u32) << b_headrm) as i32;
    let b32_inv: i32 = (0x7fffffff >> 2) / (b32_nrm >> 16);
    result = ((i64::from(a32_nrm) * i64::from(b32_inv as i16)) >> 16) as i32;
    a32_nrm = (a32_nrm as u32).wrapping_sub(
        ((((i64::from(b32_nrm) * i64::from(result)) >> 32) as i32 as u32) << 3) as i32 as u32,
    ) as i32;
    result = (i64::from(result) + ((i64::from(a32_nrm) * i64::from(b32_inv as i16)) >> 16)) as i32;
    let lshift: i32 = 29 + a_headrm - b_headrm - qres;
    if lshift < 0 {
        (((if 0x80000000_u32 as i32 >> -lshift > 0x7fffffff >> -lshift {
            if result > 0x80000000_u32 as i32 >> -lshift {
                0x80000000_u32 as i32 >> -lshift
            } else if result < 0x7fffffff >> -lshift {
                0x7fffffff >> -lshift
            } else {
                result
            }
        } else if result > 0x7fffffff >> -lshift {
            0x7fffffff >> -lshift
        } else if result < 0x80000000_u32 as i32 >> -lshift {
            0x80000000_u32 as i32 >> -lshift
        } else {
            result
        }) as u32)
            << -lshift) as i32
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

///
/// Invert int32 value and return result as int32 in a given Q-domain
///
/// returns a good approximation of "(1 << qres) / b32"
/// Upstream C: silk/Inlines.h:silk_INVERSE32_varQ
#[inline]
#[must_use]
pub(crate) fn silk_inverse32_varq(b32: i32, qres: i32) -> i32 {
    let mut result: i32;
    let b_headrm: i32 = silk_clz32(if b32 > 0 { b32 } else { -b32 }) - 1;
    let b32_nrm: i32 = ((b32 as u32) << b_headrm) as i32;
    let b32_inv: i32 = (0x7fffffff >> 2) / (b32_nrm >> 16);
    result = ((b32_inv as u32) << 16) as i32;
    let err_q32: i32 =
        (((((1) << 29) - ((i64::from(b32_nrm) * i64::from(b32_inv as i16)) >> 16) as i32) as u32)
            << 3) as i32;
    result = (i64::from(result) + ((i64::from(err_q32) * i64::from(b32_inv)) >> 16)) as i32;
    let lshift: i32 = 61 - b_headrm - qres;
    if lshift <= 0 {
        (((if 0x80000000_u32 as i32 >> -lshift > 0x7fffffff >> -lshift {
            if result > 0x80000000_u32 as i32 >> -lshift {
                0x80000000_u32 as i32 >> -lshift
            } else if result < 0x7fffffff >> -lshift {
                0x7fffffff >> -lshift
            } else {
                result
            }
        } else if result > 0x7fffffff >> -lshift {
            0x7fffffff >> -lshift
        } else if result < 0x80000000_u32 as i32 >> -lshift {
            0x80000000_u32 as i32 >> -lshift
        } else {
            result
        }) as u32)
            << -lshift) as i32
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

///
// Approximation of 128 * log2() (very close inverse of silk_log2lin())
// Convert input to a log scale
/// Upstream C: silk/lin2log.c:silk_lin2log
#[must_use]
pub(crate) fn silk_lin2log(in_lin: i32) -> i32 {
    let mut lz: i32 = 0;
    let mut frac_q7: i32 = 0;
    silk_clz_frac(in_lin, &mut lz, &mut frac_q7);
    /* Piece-wise parabolic approximation */
    (i64::from(frac_q7) + ((i64::from(frac_q7 * (128 - frac_q7)) * 179_i64) >> 16)) as i32
        + (((31 - lz) as u32) << 7) as i32
}

///
/// Approximation of 2^() (very close inverse of silk_lin2log()) */
/// Convert input to a linear scale
/// Upstream C: silk/log2lin.c:silk_log2lin
#[must_use]
pub(crate) fn silk_log2lin(in_log_q7: i32) -> i32 {
    let mut out: i32;

    if in_log_q7 < 0 {
        return 0;
    } else if in_log_q7 >= 3967 {
        return i32::MAX;
    }
    out = (1) << (in_log_q7 >> 7);
    let frac_q7: i32 = in_log_q7 & 0x7f;
    if in_log_q7 < 2048 {
        out = out
            + ((out
                * (i64::from(frac_q7)
                    + ((i64::from(i32::from(frac_q7 as i16) * i32::from((128 - frac_q7) as i16))
                        * i64::from(-174_i16))
                        >> 16)) as i32)
                >> 7);
    } else {
        out = out
            + (out >> 7)
                * (i64::from(frac_q7)
                    + ((i64::from(i32::from(frac_q7 as i16) * i32::from((128 - frac_q7) as i16))
                        * i64::from(-174_i16))
                        >> 16)) as i32;
    }
    out
}

/// Upstream C: silk/sigm_Q15.c:silk_sigm_Q15
#[must_use]
pub(crate) fn silk_sigm_q15(mut in_q5: i32) -> i32 {
    let ind: i32;
    if in_q5 < 0 {
        in_q5 = -in_q5;
        if in_q5 >= 6 * 32 {
            0
        } else {
            ind = in_q5 >> 5;
            SIGM_LUT_NEG_Q15[ind as usize]
                - i32::from(SIGM_LUT_SLOPE_Q10[ind as usize] as i16)
                    * i32::from((in_q5 & 0x1f) as i16)
        }
    } else if in_q5 >= 6 * 32 {
        32767
    } else {
        ind = in_q5 >> 5;
        SIGM_LUT_POS_Q15[ind as usize]
            + i32::from(SIGM_LUT_SLOPE_Q10[ind as usize] as i16) * i32::from((in_q5 & 0x1f) as i16)
    }
}
