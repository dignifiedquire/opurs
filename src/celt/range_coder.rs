//! Range coder, the entropy coder of all Opus layers.
//!
//! Upstream C: `celt/entcode.c`
//! Upstream C: `celt/entcode.h`
//! Upstream C: `celt/entdec.c`
//! Upstream C: `celt/entenc.c`

#![forbid(unsafe_code)]

use crate::celt::math::{celt_udiv, ilog};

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

/// Upstream C: celt/entcode.h:EC_UINT_BITS
pub(crate) const EC_UINT_BITS: i32 = 8;

/// Upstream C: celt/entcode.h:EC_WINDOW_SIZE
pub(crate) const EC_WINDOW_SIZE: i32 = size_of::<EcWindow>() as i32 * 8;

/// Upstream C: celt/entcode.h:BITRES
pub(crate) const BITRES: i32 = 3;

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
    this.nbits_total - ilog(this.rng)
}

/// Upstream C: celt/entcode.c:ec_tell_frac
#[must_use]
pub fn ec_tell_frac(this: &EcCtx<'_>) -> u32 {
    const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];

    let mut l: i32;
    let mut b: u32;
    let nbits: u32 = (this.nbits_total << BITRES) as u32;
    l = ilog(this.rng);
    let r: u32 = this.rng >> (l - 16);
    b = (r >> 12).wrapping_sub(8);
    b = b.wrapping_add(i32::from(r > CORRECTION[b as usize]) as u32);
    l = ((l << 3) as u32).wrapping_add(b) as i32;
    nbits.wrapping_sub(l as u32)
}

/// Upstream C: celt/entdec.h:ec_dec
pub(crate) type EcDec<'a> = EcCtx<'a>;

/// Upstream C: celt/entdec.c:ec_read_byte
#[inline]
fn ec_read_byte(this: &mut EcDec<'_>) -> i32 {
    if this.offs < this.storage {
        let res = i32::from(this.buf[this.offs as usize]);

        this.offs += 1;

        res
    } else {
        0
    }
}

/// Upstream C: celt/entdec.c:ec_read_byte_from_end
#[inline]
fn ec_read_byte_from_end(this: &mut EcDec<'_>) -> i32 {
    if this.end_offs < this.storage {
        this.end_offs += 1;

        i32::from(this.buf[(this.storage - this.end_offs) as usize])
    } else {
        0
    }
}

/// Upstream C: celt/entdec.c:ec_dec_normalize
#[inline]
fn ec_dec_normalize(this: &mut EcDec<'_>) {
    while this.rng <= EC_CODE_BOT {
        let mut sym: i32;
        this.nbits_total += EC_SYM_BITS;
        this.rng <<= EC_SYM_BITS;
        sym = this.rem;
        this.rem = ec_read_byte(this);
        sym = (sym << EC_SYM_BITS | this.rem) >> (EC_SYM_BITS - EC_CODE_EXTRA);
        this.val = (this.val << EC_SYM_BITS).wrapping_add(EC_SYM_MAX & !sym as u32)
            & EC_CODE_TOP.wrapping_sub(1);
    }
}

/// Upstream C: celt/entdec.c:ec_dec_init
#[inline]
pub fn ec_dec_init(buf: &mut [u8]) -> EcDec<'_> {
    let mut this = EcDec {
        storage: buf.len() as u32,
        buf,
        end_offs: 0,
        end_window: 0,
        nend_bits: 0,
        nbits_total: EC_CODE_BITS + 1 - (EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS * EC_SYM_BITS,
        offs: 0,
        rng: 1 << EC_CODE_EXTRA,
        val: 0,
        ext: 0,
        rem: 0,
        error: 0,
    };

    let rem = ec_read_byte(&mut this);
    this.rem = rem;
    this.val = (this.rng)
        .wrapping_sub(1)
        .wrapping_sub((this.rem >> (EC_SYM_BITS - EC_CODE_EXTRA)) as u32);

    ec_dec_normalize(&mut this);

    this
}

/// Upstream C: celt/entdec.c:ec_decode
#[inline]
pub fn ec_decode(this: &mut EcDec<'_>, mut _ft: u32) -> u32 {
    this.ext = celt_udiv(this.rng, _ft);
    let s: u32 = (this.val).wrapping_div(this.ext);

    _ft.wrapping_sub(s.wrapping_add(1).wrapping_add(
        _ft.wrapping_sub(s.wrapping_add(1)) & -i32::from(_ft < s.wrapping_add(1)) as u32,
    ))
}

/// Upstream C: celt/entdec.c:ec_decode_bin
#[inline]
pub fn ec_decode_bin(this: &mut EcDec<'_>, mut _bits: u32) -> u32 {
    this.ext = this.rng >> _bits;
    let s: u32 = (this.val).wrapping_div(this.ext);

    (1_u32 << _bits).wrapping_sub(s.wrapping_add(1).wrapping_add(
        (1_u32 << _bits).wrapping_sub(s.wrapping_add(1))
            & -i32::from(1_u32 << _bits < s.wrapping_add(1)) as u32,
    ))
}

/// Upstream C: celt/entdec.c:ec_dec_update
#[inline]
pub fn ec_dec_update(mut _this: &mut EcDec<'_>, mut _fl: u32, mut _fh: u32, mut _ft: u32) {
    let s: u32 = (_this.ext).wrapping_mul(_ft.wrapping_sub(_fh));
    _this.val = _this.val.wrapping_sub(s);
    _this.rng = if _fl > 0 {
        (_this.ext).wrapping_mul(_fh.wrapping_sub(_fl))
    } else {
        (_this.rng).wrapping_sub(s)
    };
    ec_dec_normalize(_this);
}

/// Upstream C: celt/entdec.c:ec_dec_bit_logp
#[inline]
pub fn ec_dec_bit_logp(mut _this: &mut EcDec<'_>, mut _logp: u32) -> i32 {
    let r: u32 = _this.rng;
    let d: u32 = _this.val;
    let s: u32 = r >> _logp;
    let ret: i32 = i32::from(d < s);
    if ret == 0 {
        _this.val = d.wrapping_sub(s);
    }
    _this.rng = if ret != 0 { s } else { r.wrapping_sub(s) };
    ec_dec_normalize(_this);

    ret
}

/// Upstream C: celt/entdec.c:ec_dec_icdf
#[inline]
pub fn ec_dec_icdf(mut _this: &mut EcDec<'_>, icdf: &[u8], mut _ftb: u32) -> i32 {
    let mut s: u32;
    let mut t: u32;
    let mut ret: i32;
    s = _this.rng;
    let d: u32 = _this.val;
    let r: u32 = s >> _ftb;
    ret = -1;
    loop {
        t = s;
        ret += 1;
        s = r.wrapping_mul(u32::from(icdf[ret as usize]));
        if d >= s {
            break;
        }
    }
    _this.val = d.wrapping_sub(s);
    _this.rng = t.wrapping_sub(s);
    ec_dec_normalize(_this);

    ret
}

/// Upstream C: celt/entdec.c:ec_dec_icdf16
#[inline]
#[cfg(feature = "dred")]
pub(crate) fn ec_dec_icdf16(this: &mut EcDec<'_>, icdf: &[u16], ftb: u32) -> i32 {
    let s_init = this.rng;
    let d = this.val;
    let r = s_init >> ftb;
    let mut ret: i32 = -1;
    let mut t;
    let mut s = s_init;
    loop {
        t = s;
        ret += 1;
        s = r.wrapping_mul(u32::from(icdf[ret as usize]));
        if d >= s {
            break;
        }
    }
    this.val = d.wrapping_sub(s);
    this.rng = t.wrapping_sub(s);
    ec_dec_normalize(this);

    ret
}

/// Upstream C: celt/entdec.c:ec_dec_uint
#[inline]
pub fn ec_dec_uint(mut _this: &mut EcDec<'_>, mut _ft: u32) -> u32 {
    let ft: u32;
    let s: u32;
    let mut ftb: i32;
    debug_assert!(_ft > 1);
    _ft = _ft.wrapping_sub(1);
    ftb = ilog(_ft);
    if ftb > EC_UINT_BITS {
        ftb -= EC_UINT_BITS;
        ft = (_ft >> ftb).wrapping_add(1);
        s = ec_decode(_this, ft);
        ec_dec_update(_this, s, s.wrapping_add(1), ft);
        let t: u32 = s << ftb | ec_dec_bits(_this, ftb as u32);
        if t <= _ft {
            return t;
        }
        _this.error = 1;
        _ft
    } else {
        _ft = _ft.wrapping_add(1);
        s = ec_decode(_this, _ft);
        ec_dec_update(_this, s, s.wrapping_add(1), _ft);
        s
    }
}

/// Upstream C: celt/entdec.c:ec_dec_bits
#[inline]
pub fn ec_dec_bits(mut _this: &mut EcDec<'_>, mut _bits: u32) -> u32 {
    let mut window: EcWindow;
    let mut available: i32;

    window = _this.end_window;
    available = _this.nend_bits;
    if (available as u32) < _bits {
        loop {
            window |= (ec_read_byte_from_end(_this) as EcWindow) << available;
            available += EC_SYM_BITS;
            if available > EC_WINDOW_SIZE - EC_SYM_BITS {
                break;
            }
        }
    }
    let ret: u32 = window & (1_u32 << _bits).wrapping_sub(1);
    window >>= _bits;
    available = (available as u32).wrapping_sub(_bits) as i32;
    _this.end_window = window;
    _this.nend_bits = available;
    _this.nbits_total = (_this.nbits_total as u32).wrapping_add(_bits) as i32;

    ret
}

/// Upstream C: celt/entenc.h:ec_enc
pub(crate) type EcEnc<'a> = EcCtx<'a>;

/// Upstream C: celt/entenc.c:ec_write_byte
#[inline]
fn ec_write_byte(this: &mut EcEnc<'_>, value: u32) -> i32 {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_write_byte(0x{:x} @ 0x{:x})", value, this.offs);
    if this.offs + this.end_offs >= this.storage {
        return -1;
    }

    this.buf[this.offs as usize] = value as u8;
    this.offs += 1;

    0
}

/// Upstream C: celt/entenc.c:ec_write_byte_at_end
#[inline]
fn ec_write_byte_at_end(this: &mut EcEnc<'_>, value: u32) -> i32 {
    #[cfg(feature = "ent-dump")]
    eprintln!(
        "ec_write_byte_at_end(0x{:x} @ 0x{:x})",
        value, this.end_offs
    );
    if this.offs + this.end_offs >= this.storage {
        return -1;
    }

    this.end_offs += 1;
    this.buf[(this.storage - this.end_offs) as usize] = value as u8;

    0
}

/// Upstream C: celt/entenc.c:ec_enc_carry_out
#[inline]
fn ec_enc_carry_out(this: &mut EcEnc<'_>, c: i32) {
    if c as u32 != EC_SYM_MAX {
        let carry: i32 = c >> EC_SYM_BITS;
        if this.rem >= 0 {
            this.error |= ec_write_byte(this, (this.rem + carry) as u32);
        }
        if this.ext > 0 {
            let sym: u32 = EC_SYM_MAX.wrapping_add(carry as u32) & EC_SYM_MAX;
            loop {
                this.error |= ec_write_byte(this, sym);
                this.ext -= 1;
                if this.ext == 0 {
                    break;
                }
            }
        }
        this.rem = (c as u32 & EC_SYM_MAX) as i32;
    } else {
        this.ext += 1;
    };
}

/// Upstream C: celt/entenc.c:ec_enc_normalize
#[inline]
fn ec_enc_normalize(this: &mut EcEnc<'_>) {
    while this.rng <= EC_CODE_BOT {
        ec_enc_carry_out(this, (this.val >> EC_CODE_SHIFT) as i32);
        this.val = this.val << EC_SYM_BITS & EC_CODE_TOP.wrapping_sub(1);
        this.rng <<= EC_SYM_BITS;
        this.nbits_total += EC_SYM_BITS;
    }
}

/// Upstream C: celt/entenc.c:ec_enc_init
pub fn ec_enc_init(buf: &mut [u8]) -> EcEnc<'_> {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_init()");
    EcEnc {
        storage: buf.len() as u32,
        buf,
        end_offs: 0,
        end_window: 0,
        nend_bits: 0,
        nbits_total: EC_CODE_BITS + 1,
        offs: 0,
        rng: EC_CODE_TOP,
        val: 0,
        ext: 0,
        rem: -1,
        error: 0,
    }
}

/// Upstream C: celt/entenc.c:ec_encode
#[inline]
pub fn ec_encode(this: &mut EcEnc<'_>, mut _fl: u32, mut _fh: u32, mut _ft: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_encode({}, {}, {})", _fl, _fh, _ft);

    let r: u32 = celt_udiv(this.rng, _ft);
    if _fl > 0 {
        this.val = this
            .val
            .wrapping_add((this.rng).wrapping_sub(r.wrapping_mul(_ft.wrapping_sub(_fl))));
        this.rng = r.wrapping_mul(_fh.wrapping_sub(_fl));
    } else {
        this.rng = this.rng.wrapping_sub(r.wrapping_mul(_ft.wrapping_sub(_fh)));
    }
    ec_enc_normalize(this);
}

/// Upstream C: celt/entenc.c:ec_encode_bin
#[inline]
pub fn ec_encode_bin(this: &mut EcEnc<'_>, mut _fl: u32, mut _fh: u32, mut _bits: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_encode_bin({}, {}, {})", _fl, _fh, _bits);

    let r: u32 = this.rng >> _bits;
    if _fl > 0 {
        this.val = this.val.wrapping_add(
            this.rng
                .wrapping_sub(r.wrapping_mul((1_u32 << _bits).wrapping_sub(_fl))),
        );
        this.rng = r.wrapping_mul(_fh.wrapping_sub(_fl));
    } else {
        this.rng = this
            .rng
            .wrapping_sub(r.wrapping_mul((1_u32 << _bits).wrapping_sub(_fh)));
    }
    ec_enc_normalize(this);
}

/// Upstream C: celt/entenc.c:ec_enc_bit_logp
#[inline]
pub fn ec_enc_bit_logp(this: &mut EcEnc<'_>, mut _val: i32, mut _logp: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_bit_logp({}, {})", _val, _logp);
    let mut r: u32;

    r = this.rng;
    let l: u32 = this.val;
    let s: u32 = r >> _logp;
    r = r.wrapping_sub(s);
    if _val != 0 {
        this.val = l.wrapping_add(r);
    }
    this.rng = if _val != 0 { s } else { r };
    ec_enc_normalize(this);
}

/// Upstream C: celt/entenc.c:ec_enc_icdf
#[inline]
pub fn ec_enc_icdf(this: &mut EcEnc<'_>, s: i32, icdf: &[u8], ftb: u32) {
    // we do a sub-slice here because the C code doesn't have an idea about the icdf length (it doesn't need to)
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_icdf({}, {:?}, {})", s, &icdf[..=(s as usize)], ftb);

    let r: u32 = this.rng >> ftb;
    if s > 0 {
        this.val = this.val.wrapping_add(
            this.rng
                .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize - 1]))),
        );
        this.rng =
            r.wrapping_mul((i32::from(icdf[s as usize - 1]) - i32::from(icdf[s as usize])) as u32);
    } else {
        this.rng = this
            .rng
            .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize])));
    }
    ec_enc_normalize(this);
}

/// Upstream C: celt/entenc.c:ec_enc_icdf16
#[inline]
#[cfg(feature = "dred")]
pub(crate) fn ec_enc_icdf16(this: &mut EcEnc<'_>, s: i32, icdf: &[u16], ftb: u32) {
    let r: u32 = this.rng >> ftb;
    if s > 0 {
        this.val = this.val.wrapping_add(
            this.rng
                .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize - 1]))),
        );
        this.rng =
            r.wrapping_mul((i32::from(icdf[s as usize - 1]) - i32::from(icdf[s as usize])) as u32);
    } else {
        this.rng = this
            .rng
            .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize])));
    }
    ec_enc_normalize(this);
}

/// Upstream C: celt/entenc.c:ec_enc_uint
#[inline]
pub fn ec_enc_uint(mut _this: &mut EcEnc<'_>, mut _fl: u32, mut _ft: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_uint({}, {})", _fl, _ft);
    let ft: u32;
    let fl: u32;
    let mut ftb: i32;
    debug_assert!(_ft > 1);
    _ft = _ft.wrapping_sub(1);
    ftb = ilog(_ft);
    if ftb > EC_UINT_BITS {
        ftb -= EC_UINT_BITS;
        ft = (_ft >> ftb).wrapping_add(1);
        fl = _fl >> ftb;
        ec_encode(_this, fl, fl.wrapping_add(1), ft);
        ec_enc_bits(_this, _fl & (1_u32 << ftb).wrapping_sub(1), ftb as u32);
    } else {
        ec_encode(_this, _fl, _fl.wrapping_add(1), _ft.wrapping_add(1));
    };
}

/// Upstream C: celt/entenc.c:ec_enc_bits
#[inline]
pub fn ec_enc_bits(this: &mut EcEnc<'_>, mut _fl: u32, mut _bits: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_bits({}, {})", _fl, _bits);
    let mut window: EcWindow;
    let mut used: i32;
    window = this.end_window;
    used = this.nend_bits;
    debug_assert!(_bits > 0);
    if (used as u32).wrapping_add(_bits) > EC_WINDOW_SIZE as u32 {
        loop {
            this.error |= ec_write_byte_at_end(this, window & EC_SYM_MAX);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
            if used < EC_SYM_BITS {
                break;
            }
        }
    }
    window |= _fl << used;
    used = (used as u32).wrapping_add(_bits) as i32;
    this.end_window = window;
    this.nend_bits = used;
    this.nbits_total = (this.nbits_total as u32).wrapping_add(_bits) as i32;
}

/// Upstream C: celt/entenc.c:ec_enc_patch_initial_bits
pub fn ec_enc_patch_initial_bits(this: &mut EcEnc<'_>, mut _val: u32, mut _nbits: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_patch_initial_bits({}, {})", _val, _nbits);

    debug_assert!(_nbits <= 8);
    let shift: i32 = (EC_SYM_BITS as u32).wrapping_sub(_nbits) as i32;
    let mask: u32 = ((((1) << _nbits) - 1) << shift) as u32;
    if this.offs > 0 {
        this.buf[0] = (u32::from(this.buf[0]) & !mask | _val << shift) as u8;
    } else if this.rem >= 0 {
        this.rem = (this.rem as u32 & !mask | _val << shift) as i32;
    } else if this.rng <= EC_CODE_TOP >> _nbits {
        this.val = this.val & !(mask << EC_CODE_SHIFT) | _val << (EC_CODE_SHIFT + shift);
    } else {
        this.error = -1;
    };
}

/// Upstream C: celt/entenc.c:ec_enc_shrink
pub(crate) fn ec_enc_shrink(this: &mut EcEnc<'_>, new_size: u32) {
    #[cfg(feature = "ent-dump")]
    eprintln!("ec_enc_shrink({})", new_size);
    debug_assert!((this.offs).wrapping_add(this.end_offs) <= new_size);

    this.buf.copy_within(
        (this.storage - this.end_offs) as usize..this.storage as usize,
        (new_size - this.end_offs) as usize,
    );
    this.storage = new_size;
}

/// Upstream C: celt/entenc.c:ec_enc_done
pub fn ec_enc_done(this: &mut EcEnc<'_>) {
    let mut window: EcWindow;
    let mut used: i32;
    let mut msk: u32;
    let mut end: u32;
    let mut l: i32;
    /*We output the minimum number of bits that ensures that the symbols encoded
    thus far will be decoded correctly regardless of the bits that follow.*/
    l = EC_CODE_BITS - ilog(this.rng);
    msk = EC_CODE_TOP.wrapping_sub(1) >> l;
    end = (this.val).wrapping_add(msk) & !msk;
    if end | msk >= (this.val).wrapping_add(this.rng) {
        l += 1;
        msk >>= 1;
        end = (this.val).wrapping_add(msk) & !msk;
    }
    while l > 0 {
        ec_enc_carry_out(this, (end >> EC_CODE_SHIFT) as i32);
        end = end << EC_SYM_BITS & EC_CODE_TOP.wrapping_sub(1);
        l -= EC_SYM_BITS;
    }
    /*If we have a buffered byte flush it into the output buffer.*/
    if this.rem >= 0 || this.ext > 0 {
        ec_enc_carry_out(this, 0);
    }
    /*If we have buffered extra bits, flush them as well.*/
    window = this.end_window;
    used = this.nend_bits;
    while used >= EC_SYM_BITS {
        this.error |= ec_write_byte_at_end(this, window & EC_SYM_MAX);
        window >>= EC_SYM_BITS;
        used -= EC_SYM_BITS;
    }
    /*Clear any excess space and add any remaining extra bits to the last byte.*/
    if this.error == 0 {
        this.buf[this.offs as usize..(this.storage - this.end_offs) as usize].fill(0);
        if used > 0 {
            /*If there's no range coder data at all, give up.*/
            if this.end_offs >= this.storage {
                this.error = -1;
            } else {
                /*If we've busted, don't add too many extra bits to the last byte; it
                would corrupt the range coder data, and that's more important.*/
                l = -l;
                if (this.offs).wrapping_add(this.end_offs) >= this.storage && l < used {
                    window &= (((1) << l) - 1) as u32;
                    this.error = -1;
                }
                let fresh1 = &mut this.buf[(this.storage - this.end_offs - 1) as usize];
                *fresh1 = (i32::from(*fresh1) | i32::from(window as u8)) as u8;
            }
        }
    }

    #[cfg(feature = "ent-dump")]
    eprintln!(
        "ec_enc_done(): {}",
        this.buf[..this.storage as usize]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
}
