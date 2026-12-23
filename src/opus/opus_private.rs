//! Private structs and alignment utilities.
//!
//! Upstream C: `src/opus_private.h`

use core::ffi::c_void;
#[inline]
#[must_use]
pub(crate) fn align(i: i32) -> i32 {
    #[repr(C)]
    union OpusAlign {
        i: i32,
        l: i64,
        f: f32,
        p: *mut c_void,
    }
    let alignment = align_of::<OpusAlign>() as u32;
    (i as u32)
        .wrapping_add(alignment)
        .wrapping_sub(1)
        .wrapping_div(alignment)
        .wrapping_mul(alignment) as i32
}
