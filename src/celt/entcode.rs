//! Range coder shared state and utilities.
//!
//! Upstream C: `celt/entcode.c`, `celt/entcode.h`

#![forbid(unsafe_code)]

use crate::silk::fixed_point::EC_CLZ0;

/// Upstream C: celt/entcode.h
pub(crate) const EC_SYM_BITS: i32 = 8;
/// Upstream C: celt/entcode.h
pub(crate) const EC_CODE_BITS: i32 = 32;
/// Upstream C: celt/entcode.h
pub(crate) const EC_SYM_MAX: u32 = (1_u32 << EC_SYM_BITS).wrapping_sub(1);
/// Upstream C: celt/entcode.h
pub(crate) const EC_CODE_SHIFT: i32 = EC_CODE_BITS - EC_SYM_BITS - 1;
/// Upstream C: celt/entcode.h
pub(crate) const EC_CODE_TOP: u32 = 1_u32 << (EC_CODE_BITS - 1);
/// Upstream C: celt/entcode.h
pub(crate) const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
/// Upstream C: celt/entcode.h
pub(crate) const EC_CODE_EXTRA: i32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;

/// Upstream C: celt/entcode.h:ec_window
pub(crate) type EcWindow = u32;

/// Upstream C: celt/entcode.h:ec_ctx
#[derive(derive_more::Debug)]
pub struct EcCtx<'a> {
    #[debug(skip)]
    pub buf: &'a mut [u8],
    pub storage: u32,
    pub end_offs: u32,
    pub end_window: EcWindow,
    pub nend_bits: i32,
    pub nbits_total: i32,
    pub offs: u32,
    pub rng: u32,
    pub val: u32,
    pub ext: u32,
    pub rem: i32,
    pub error: i32,
}

/// Upstream C: (no direct C equivalent — Rust-only save/restore helper)
#[derive(Default, Copy, Clone, Debug)]
pub struct EcCtxSaved {
    pub storage: u32,
    pub end_offs: u32,
    pub end_window: EcWindow,
    pub nend_bits: i32,
    pub nbits_total: i32,
    pub offs: u32,
    pub rng: u32,
    pub val: u32,
    pub ext: u32,
    pub rem: i32,
    pub error: i32,
}

impl EcCtx<'_> {
    #[must_use]
    pub fn save(&self) -> EcCtxSaved {
        EcCtxSaved {
            storage: self.storage,
            end_offs: self.end_offs,
            end_window: self.end_window,
            nend_bits: self.nend_bits,
            nbits_total: self.nbits_total,
            offs: self.offs,
            rng: self.rng,
            val: self.val,
            ext: self.ext,
            rem: self.rem,
            error: self.error,
        }
    }

    /// NOTE: this function will summon dragons if you pass a `saved` value from a different `ec_ctx`.
    ///
    /// Also, you obviously don't want to pass a default `ec_ctx_saved` value.
    pub fn restore(&mut self, saved: EcCtxSaved) {
        self.storage = saved.storage;
        self.end_offs = saved.end_offs;
        self.end_window = saved.end_window;
        self.nend_bits = saved.nend_bits;
        self.nbits_total = saved.nbits_total;
        self.offs = saved.offs;
        self.rng = saved.rng;
        self.val = saved.val;
        self.ext = saved.ext;
        self.rem = saved.rem;
        self.error = saved.error;
    }
}

/// Upstream C: celt/entcode.h:EC_UINT_BITS
pub(crate) const EC_UINT_BITS: i32 = 8;
/// Upstream C: celt/entcode.h:EC_WINDOW_SIZE
pub(crate) const EC_WINDOW_SIZE: i32 = size_of::<EcWindow>() as i32 * 8;
/// Upstream C: celt/entcode.h:BITRES
pub(crate) const BITRES: i32 = 3;

/// Upstream C: celt/entcode.h:ec_get_error (macro in C)
#[inline]
#[must_use]
pub(crate) fn ec_get_error(this: &EcCtx<'_>) -> i32 {
    this.error
}

/// Upstream C: celt/entcode.h:ec_tell (macro in C)
#[inline]
#[must_use]
pub fn ec_tell(this: &EcCtx<'_>) -> i32 {
    this.nbits_total - (EC_CLZ0 - this.rng.leading_zeros() as i32)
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

/// Upstream C: celt/entcode.c:ec_tell_frac
#[must_use]
pub fn ec_tell_frac(this: &EcCtx<'_>) -> u32 {
    const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];

    let mut l: i32;
    let mut b: u32;
    let nbits: u32 = (this.nbits_total << BITRES) as u32;
    l = EC_CLZ0 - (this.rng).leading_zeros() as i32;
    let r: u32 = this.rng >> (l - 16);
    b = (r >> 12).wrapping_sub(8);
    b = b.wrapping_add(i32::from(r > CORRECTION[b as usize]) as u32);
    l = ((l << 3) as u32).wrapping_add(b) as i32;
    nbits.wrapping_sub(l as u32)
}
