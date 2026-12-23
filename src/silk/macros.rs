//! Macro equivalents for fixed-point arithmetic.
//!
//! Upstream c: `silk/macros.h`

pub(crate) const EC_CLZ0: i32 = 32;

/// Upstream c: silk/macros.h:silk_CLZ32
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
/// Upstream c: silk/macros.h:silk_SMULWB
#[inline]
#[must_use]
pub(crate) fn silk_smulwb(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32 as i16)) >> 16) as i32
}

///
/// a32 + (b32 * (opus_int32)((opus_int16)(c32))) >> 16 output have to be 32bit int
/// Upstream c: silk/macros.h:silk_SMLAWB
#[inline]
#[must_use]
pub(crate) fn silk_smlawb(a32: i32, b32: i32, c32: i32) -> i32 {
    (i64::from(a32) + ((i64::from(b32) * i64::from(c32 as i16)) >> 16)) as i32
}

///
/// (opus_int32)((opus_int16)(a3))) * (opus_int32)((opus_int16)(b32)) output have to be 32bit int
/// Upstream c: silk/macros.h:silk_SMULBB
#[inline]
#[must_use]
pub(crate) fn silk_smulbb(a32: i32, b32: i32) -> i32 {
    i32::from(a32 as i16) * i32::from(b32 as i16)
}

///
/// a32 + (b32 * (opus_int32)((opus_int16)(c32))) >> 16 output have to be 32bit int
/// Upstream c: silk/macros.h:silk_SMULWW
#[inline]
#[must_use]
pub(crate) fn silk_smulww(a32: i32, b32: i32) -> i32 {
    ((i64::from(a32) * i64::from(b32)) >> 16) as i32
}
