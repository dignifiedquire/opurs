//! Fixed-point signal processing constants and utilities.
//!
//! Upstream c: `silk/SigProc_FIX.h`

/// max Order of the LPC analysis in schur() and k2a()
pub const SILK_MAX_ORDER_LPC: usize = 24;

///
/// Rotate a32 right by 'rot' bits. Negative rot values result in rotating left. Output is 32bit int.
///
/// Note: contemporary compilers recognize the c expression below and
/// compile it into a 'ror' instruction if available. No need for OPUS_INLINE ASM!
/// Upstream c: silk/SigProc_FIX.h:silk_ROR32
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

/// Upstream c: silk/SigProc_FIX.h:silk_SMULTT
#[inline]
#[must_use]
pub(crate) fn silk_smultt(a32: i32, b32: i32) -> i32 {
    (a32 >> 16) * (b32 >> 16)
}

/// Upstream c: silk/SigProc_FIX.h:silk_SAT16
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
/// Upstream c: silk/SigProc_FIX.h:silk_LSHIFT_SAT32
#[inline]
#[must_use]
pub(crate) fn silk_lshift_sat32(a: i32, shift: i32) -> i32 {
    silk_limit(a, i32::MIN >> shift, i32::MAX >> shift) << shift
}

/// Upstream c: silk/SigProc_FIX.h:silk_RSHIFT_ROUND
#[inline]
#[must_use]
pub(crate) fn silk_rshift_round(a: i32, shift: i32) -> i32 {
    if shift == 1 {
        ((a) >> 1) + ((a) & 1)
    } else {
        (((a) >> ((shift) - 1)) + 1) >> 1
    }
}

/// Upstream c: silk/SigProc_FIX.h:silk_RSHIFT_ROUND64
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

/// Upstream c: silk/SigProc_FIX.h:silk_min_int
#[inline]
#[must_use]
pub(crate) fn silk_min_int(a: i32, b: i32) -> i32 {
    a.min(b)
}
/// Upstream c: silk/SigProc_FIX.h:silk_max_int
#[inline]
#[must_use]
pub(crate) fn silk_max_int(a: i32, b: i32) -> i32 {
    a.max(b)
}

/// Upstream c: silk/SigProc_FIX.h:silk_max_16
#[inline]
#[must_use]
pub(crate) fn silk_max_16(a: i16, b: i16) -> i16 {
    a.max(b)
}

/// Upstream c: silk/SigProc_FIX.h:silk_min_32
#[inline]
#[must_use]
pub(crate) fn silk_min_32(a: i32, b: i32) -> i32 {
    a.min(b)
}
/// Upstream c: silk/SigProc_FIX.h:silk_max_32
#[inline]
#[must_use]
pub(crate) fn silk_max_32(a: i32, b: i32) -> i32 {
    a.max(b)
}

/// Upstream c: silk/SigProc_FIX.h:silk_LIMIT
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

pub(crate) const RAND_MULTIPLIER: i32 = 196314165;
pub(crate) const RAND_INCREMENT: i32 = 907633515;

///
/// PSEUDO-RANDOM GENERATOR
///
/// Make sure to store the result as the seed for the next call (also in between
/// frames), otherwise the result won't be random at all. When only using some of the
/// bits, take the most significant bits by right-shifting.
/// Upstream c: silk/SigProc_FIX.h:silk_RAND
#[inline]
#[must_use]
pub(crate) fn silk_rand(seed: i32) -> i32 {
    seed.wrapping_mul(RAND_MULTIPLIER)
        .wrapping_add(RAND_INCREMENT)
}

/// Upstream c: silk/SigProc_FIX.h:silk_SMMUL
#[inline]
#[must_use]
pub(crate) fn silk_smmul(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32)) >> 32) as i32
}
