//! Range coder, the entropy coder of all Opus layers.
//!
//! G. N. N. Martin describes the algorithm in "Range encoding: an algorithm for removing redundancy
//! from a digitised message", 1979.
//!
//! Upstream C: `celt/entcode.c`
//! Upstream C: `celt/entcode.h`
//! Upstream C: `celt/entdec.c`
//! Upstream C: `celt/entenc.c`
//! Upstream C: `celt/mfrngcod.h`

#![forbid(unsafe_code)]

#[cfg(feature = "ent-dump")]
use alloc::{format, string::String};
use core::mem;
#[cfg(feature = "ent-dump")]
use std::eprintln;

use crate::celt::math::{ilog, udiv};

/// The number of bits in a byte, the unit of output of the range coder.
///
/// Upstream C: celt/mfrngcod.h:EC_SYM_BITS
const SYM_BITS: i32 = 8;

/// The number of bits of `val` and `rng` in [`RangeCoder`].
///
/// Upstream C: celt/mfrngcod.h:EC_CODE_BITS
const CODE_BITS: i32 = 32;

/// The largest byte.
///
/// Upstream C: celt/mfrngcod.h:EC_SYM_MAX
const SYM_MAX: u32 = (1_u32 << SYM_BITS).wrapping_sub(1);

/// The position in `val` of the next byte to write.
///
/// Upstream C: celt/mfrngcod.h:EC_CODE_SHIFT
const CODE_SHIFT: i32 = CODE_BITS - SYM_BITS - 1;

/// The largest size of the range, and the carry bit in the `val` of an encoder.
///
/// Upstream C: celt/mfrngcod.h:EC_CODE_TOP
const CODE_TOP: u32 = 1_u32 << (CODE_BITS - 1);

/// The size up to which the range is too small for the next symbol.
///
/// Upstream C: celt/mfrngcod.h:EC_CODE_BOT
const CODE_BOT: u32 = CODE_TOP >> SYM_BITS;

/// The number of high bits of the last byte read that a decoder has already used.
///
/// Upstream C: celt/mfrngcod.h:EC_CODE_EXTRA
const CODE_EXTRA: i32 = (CODE_BITS - 2) % SYM_BITS + 1;

/// The number of high bits of an integer that [`RangeCoder::encode_uint`] codes as a symbol.
///
/// Upstream C: celt/entcode.h:EC_UINT_BITS
const UINT_BITS: i32 = 8;

/// Upstream C: celt/entcode.h:EC_WINDOW_SIZE
const WINDOW_SIZE: i32 = size_of::<Window>() as i32 * 8;

/// The number of fractional bits of an amount of bits in eighths.
///
/// Upstream C: celt/entcode.h:BITRES
pub(crate) const BITRES: i32 = 3;

/// Holds raw bits on the way to or from the buffer.
///
/// It needs at least 32 bits, because up to 25 bits are added to as many as 7.
///
/// Upstream C: celt/entcode.h:ec_window
type Window = u32;

/// Whether a function that shares its code between encoder and decoder writes or reads symbols.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Direction {
    Encode,
    Decode,
}

/// The state of an encoder or a decoder over the bytes of one packet.
///
/// Symbols use the packet from the front, and raw bits use it from the end. Each symbol narrows
/// the range to a part in proportion to its probability. Before each symbol, the range has more
/// than 2^23 values, so the frequencies of a distribution add up to at most 2^23.
///
/// An encoder drops the bytes that do not fit into the buffer and sets the error. This can happen
/// as late as in [`Self::finish`], because the last bits wait in the state. A decoder reads zeros
/// past the end without an error, so only [`Self::tell`] shows that a packet is too short.
///
/// The encoding methods write nothing on a decoder. They set the error there, at the latest in
/// [`Self::finish`].
///
/// Upstream C: celt/entcode.h:ec_ctx
#[derive(derive_more::Debug)]
pub struct RangeCoder<'a> {
    /// The bytes to decode. Empty in an encoder.
    #[debug(skip)]
    input: &'a [u8],
    /// The bytes to encode to. Empty in a decoder, where writing sets `error`.
    #[debug(skip)]
    buf: &'a mut [u8],
    /// The number of bytes written or read at the end of the packet.
    end_offs: usize,
    /// Raw bits that wait to be written or used, the next ones at the lowest position.
    end_window: Window,
    /// The number of bits in `end_window`.
    nend_bits: i32,
    /// The number of bits used so far plus the number of bits in `rng`.
    nbits_total: i32,
    /// The number of bytes written or read at the front of the packet.
    offs: usize,
    /// The number of values in the range.
    rng: u32,
    /// In an encoder, the lowest value of the range.
    ///
    /// In a decoder, the distance from the input up to the highest value of the range.
    val: u32,
    /// In an encoder, the number of bytes of 0xFF after `rem` that wait for a carry.
    ///
    /// In a decoder, the number of values for a frequency of 1, from [`Self::decode`] to
    /// [`Self::update_decoder`].
    ext: u32,
    /// In an encoder, the last byte before those of `ext`, or -1 before the first byte.
    ///
    /// In a decoder, the last byte read. Its lowest bit is not used yet.
    rem: i32,
    error: bool,
}

impl<'a> RangeCoder<'a> {
    /// Returns an encoder that writes to `buf`.
    ///
    /// The raw bits go to the end of `buf`, so it has the length of the packet.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_init
    pub fn new_encoder(buf: &'a mut [u8]) -> Self {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_init()");
        RangeCoder {
            input: &[],
            buf,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: CODE_BITS + 1,
            offs: 0,
            rng: CODE_TOP,
            val: 0,
            ext: 0,
            rem: -1,
            error: false,
        }
    }

    /// Returns a decoder of the packet `input`.
    ///
    /// `input` needs the exact length of the packet, because the raw bits start at its end.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_init
    #[inline]
    #[must_use]
    pub fn new_decoder(input: &'a [u8]) -> Self {
        let mut this = Self {
            input,
            buf: &mut [],
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            // `normalize_decoder` adds the bits it reads, and then the count is that of an encoder.
            nbits_total: CODE_BITS + 1 - (CODE_BITS - CODE_EXTRA) / SYM_BITS * SYM_BITS,
            offs: 0,
            rng: 1 << CODE_EXTRA,
            val: 0,
            ext: 0,
            rem: 0,
            error: false,
        };

        let rem = this.read_byte();
        this.rem = rem;
        this.val = (this.rng)
            .wrapping_sub(1)
            .wrapping_sub((this.rem >> (SYM_BITS - CODE_EXTRA)) as u32);

        this.normalize_decoder();

        this
    }

    /// Returns the state for [`Self::restore`], without the bytes in the buffer.
    #[must_use]
    pub fn snapshot(&self) -> RangeCoderSnapshot {
        RangeCoderSnapshot {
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

    /// Restores a state that [`snapshot`](Self::snapshot) of the same coder returned.
    ///
    /// This does not restore the length of the packet. A snapshot of another coder, a default
    /// snapshot, or one from before the packet got shorter leaves the coder in an invalid state.
    pub fn restore(&mut self, saved: RangeCoderSnapshot) {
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

    /// Returns whether the coder has failed.
    ///
    /// An encoder fails if its buffer is too small, or if [`Self::patch_initial_bits`] finds too
    /// few bits. A decoder fails if [`Self::decode_uint`] reads a value past the limit.
    ///
    /// Upstream C: celt/entcode.h:ec_get_error (macro in C)
    #[inline]
    #[must_use]
    pub fn error(&self) -> bool {
        self.error
    }

    /// Returns the current size of the range.
    ///
    /// After the last symbol this is the final range of the packet.
    #[inline]
    #[must_use]
    pub fn rng(&self) -> u32 {
        self.rng
    }

    /// Returns the number of bytes used at the front of the packet.
    ///
    /// Upstream C: celt/entcode.h:ec_range_bytes
    #[inline]
    #[must_use]
    pub fn range_bytes(&self) -> usize {
        self.offs
    }

    /// Returns the buffer of an encoder, with the coded bytes first and the raw bits last.
    ///
    /// Upstream C: celt/entcode.h:ec_get_buffer
    #[inline]
    #[must_use]
    pub(crate) fn buffer(&self) -> &[u8] {
        self.buf
    }

    /// Returns the buffer for writing back bytes saved from [`Self::buffer`].
    #[inline]
    #[must_use]
    pub(crate) fn buffer_mut(&mut self) -> &mut [u8] {
        self.buf
    }

    /// Returns the size of the input or of the buffer in bits.
    #[inline]
    #[must_use]
    pub(crate) fn buffer_bits(&self) -> i32 {
        (self.input.len() + self.buf.len()) as i32 * 8
    }

    /// Returns the number of bits used so far, rounded up.
    ///
    /// The number includes 1 bit for the end of the packet, so it starts at 1. A packet of this
    /// many bits holds everything coded so far. Encoder and decoder agree on the number after the
    /// same symbols, so it can control how the next symbols are coded.
    ///
    /// Upstream C: celt/entcode.h:ec_tell (macro in C)
    #[inline]
    #[must_use]
    pub fn tell(&self) -> i32 {
        self.nbits_total - ilog(self.rng)
    }

    /// Returns the value of [`Self::tell`] as a `usize`.
    #[inline]
    #[must_use]
    pub(crate) fn used_bits(&self) -> usize {
        self.tell() as usize
    }

    /// Marks bits as used until [`Self::tell`] returns `bits`.
    pub(crate) fn skip_to(&mut self, bits: i32) {
        self.nbits_total += bits - self.tell();
    }

    /// Returns the same number as [`Self::tell`] in eighths of a bit, rounded up to an eighth.
    ///
    /// Upstream C: celt/entcode.c:ec_tell_frac
    #[must_use]
    pub fn tell_frac(&self) -> i32 {
        // `2^(15 + (i + 1) / 8)`, the limits between the eighths of the logarithm of `r`.
        const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];

        let l = ilog(self.rng);
        let r: u32 = self.rng >> (l - 16);
        // The 3 bits after the highest one give the number of eighths, or 1 less.
        let b = (r >> 12).wrapping_sub(8);
        let b = b as i32 + i32::from(r > CORRECTION[b as usize]);
        (self.nbits_total << BITRES) - ((l << 3) + b)
    }

    /// Reads the next byte at the front, or 0 past the end of the input.
    ///
    /// Upstream C: celt/entdec.c:ec_read_byte
    #[inline]
    fn read_byte(&mut self) -> i32 {
        if let Some(&byte) = self.input.get(self.offs) {
            self.offs += 1;

            i32::from(byte)
        } else {
            0
        }
    }

    /// Reads the next byte at the end, or 0 past the front of the input.
    ///
    /// Upstream C: celt/entdec.c:ec_read_byte_from_end
    #[inline]
    fn read_byte_from_end(&mut self) -> i32 {
        if self.end_offs < self.input.len() {
            self.end_offs += 1;

            i32::from(self.input[self.input.len() - self.end_offs])
        } else {
            0
        }
    }

    /// Reads bytes until the range is large enough for the next symbol.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_normalize
    #[inline]
    fn normalize_decoder(&mut self) {
        while self.rng <= CODE_BOT {
            let mut sym: i32;
            self.nbits_total += SYM_BITS;
            self.rng <<= SYM_BITS;
            sym = self.rem;
            self.rem = self.read_byte();
            // The next bits are the lowest one of the last byte and the highest 7 of the new byte.
            sym = (sym << SYM_BITS | self.rem) >> (SYM_BITS - CODE_EXTRA);
            // `val` counts down from the top of the range, so it takes the inverted bits.
            self.val = (self.val << SYM_BITS).wrapping_add(SYM_MAX & !sym as u32)
                & CODE_TOP.wrapping_sub(1);
        }
    }

    /// Returns a cumulative frequency of the next symbol out of `ft`.
    ///
    /// The result is in the `fl..fh` of the symbol, as described at [`Self::encode`]. Exactly one
    /// call of [`Self::update_decoder`] has to follow. `ft` is the same as in the encoder.
    ///
    /// Upstream C: celt/entdec.c:ec_decode
    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        self.ext = udiv(self.rng, ft);
        let s: u32 = (self.val).wrapping_div(self.ext);

        ft.wrapping_sub(s.wrapping_add(1).wrapping_add(
            ft.wrapping_sub(s.wrapping_add(1)) & -i32::from(ft < s.wrapping_add(1)) as u32,
        ))
    }

    /// Returns the result of [`Self::decode`] for an `ft` of `1 << bits`.
    ///
    /// `bits` is at most 23.
    ///
    /// Upstream C: celt/entdec.c:ec_decode_bin
    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        self.ext = self.rng >> bits;
        let s: u32 = (self.val).wrapping_div(self.ext);

        (1_u32 << bits).wrapping_sub(s.wrapping_add(1).wrapping_add(
            (1_u32 << bits).wrapping_sub(s.wrapping_add(1))
                & -i32::from(1_u32 << bits < s.wrapping_add(1)) as u32,
        ))
    }

    /// Moves past the symbol that [`Self::decode`] or [`Self::decode_bin`] has found.
    ///
    /// `fl` and `fh` are the cumulative frequencies before and after the symbol. `ft` is the same
    /// as in that call.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_update
    #[inline]
    pub fn update_decoder(&mut self, fl: u32, fh: u32, ft: u32) {
        let s: u32 = (self.ext).wrapping_mul(ft.wrapping_sub(fh));
        self.val = self.val.wrapping_sub(s);
        self.rng = if fl > 0 {
            (self.ext).wrapping_mul(fh.wrapping_sub(fl))
        } else {
            (self.rng).wrapping_sub(s)
        };
        self.normalize_decoder();
    }

    /// Decodes a flag that is true with the probability `1 / (1 << logp)`.
    ///
    /// `logp` is from 1 to 23.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_bit_logp
    #[inline]
    pub fn decode_bit_logp(&mut self, logp: u32) -> bool {
        let r: u32 = self.rng;
        let d: u32 = self.val;
        let s: u32 = r >> logp;
        let ret = d < s;
        if !ret {
            self.val = d.wrapping_sub(s);
        }
        self.rng = if ret { s } else { r.wrapping_sub(s) };
        self.normalize_decoder();

        ret
    }

    /// Decodes a symbol that [`Self::encode_icdf`] has coded with the same `icdf` and `ftb`.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_icdf
    #[inline]
    pub fn decode_icdf(&mut self, icdf: &[u8], ftb: u32) -> i32 {
        let mut s: u32;
        let mut t: u32;
        let mut ret: i32;
        s = self.rng;
        let d: u32 = self.val;
        let r: u32 = s >> ftb;
        ret = -1;
        loop {
            t = s;
            ret += 1;
            s = r.wrapping_mul(u32::from(icdf[ret as usize]));
            if d >= s {
                break;
            }
        }
        self.val = d.wrapping_sub(s);
        self.rng = t.wrapping_sub(s);
        self.normalize_decoder();

        ret
    }

    /// Decodes a symbol that [`Self::encode_icdf16`] has coded with the same `icdf` and `ftb`.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_icdf16
    #[inline]
    #[cfg(feature = "dred")]
    pub(crate) fn decode_icdf16(&mut self, icdf: &[u16], ftb: u32) -> i32 {
        let s_init = self.rng;
        let d = self.val;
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
        self.val = d.wrapping_sub(s);
        self.rng = t.wrapping_sub(s);
        self.normalize_decoder();

        ret
    }

    /// Decodes an integer that [`Self::encode_uint`] has coded with the same `ft`.
    ///
    /// If the packet holds a value of `ft` or more, this sets the error and returns `ft - 1`.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_uint
    #[inline]
    pub fn decode_uint(&mut self, ft: u32) -> u32 {
        debug_assert!(ft > 1);
        let last = ft.wrapping_sub(1);
        let mut ftb = ilog(last);
        if ftb > UINT_BITS {
            ftb -= UINT_BITS;
            let ft = (last >> ftb).wrapping_add(1);
            let s = self.decode(ft);
            self.update_decoder(s, s.wrapping_add(1), ft);
            let t = s << ftb | self.decode_bits(ftb as u32);
            if t <= last {
                return t;
            }
            self.error = true;
            last
        } else {
            let s = self.decode(ft);
            self.update_decoder(s, s.wrapping_add(1), ft);
            s
        }
    }

    /// Reads `bits` raw bits from the end of the input.
    ///
    /// `bits` is at most 25.
    ///
    /// Upstream C: celt/entdec.c:ec_dec_bits
    #[inline]
    pub fn decode_bits(&mut self, bits: u32) -> u32 {
        let mut window: Window;
        let mut available: i32;

        window = self.end_window;
        available = self.nend_bits;
        if (available as u32) < bits {
            loop {
                window |= (self.read_byte_from_end() as Window) << available;
                available += SYM_BITS;
                if available > WINDOW_SIZE - SYM_BITS {
                    break;
                }
            }
        }
        let ret: u32 = window & (1_u32 << bits).wrapping_sub(1);
        window >>= bits;
        available = (available as u32).wrapping_sub(bits) as i32;
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total = (self.nbits_total as u32).wrapping_add(bits) as i32;

        ret
    }

    /// Writes a byte, or sets the error if the buffer is full.
    ///
    /// Upstream C: celt/entenc.c:ec_write_byte
    #[inline]
    fn write_byte(&mut self, value: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_write_byte(0x{:x} @ 0x{:x})", value, self.offs);
        let len = self.buf.len();
        match self.buf.get_mut(self.offs) {
            Some(byte) if self.offs + self.end_offs < len => {
                *byte = value as u8;
                self.offs += 1;
            }
            _ => self.error = true,
        }
    }

    /// Writes a byte before those at the end of the buffer, or sets the error if it is full.
    ///
    /// Upstream C: celt/entenc.c:ec_write_byte_at_end
    #[inline]
    fn write_byte_at_end(&mut self, value: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!(
            "ec_write_byte_at_end(0x{:x} @ 0x{:x})",
            value, self.end_offs
        );
        if self.offs + self.end_offs >= self.buf.len() {
            self.error = true;
            return;
        }

        self.end_offs += 1;
        let i = self.buf.len() - self.end_offs;
        self.buf[i] = value as u8;
    }

    /// Takes the lowest 8 bits of `c` as the next byte, and bit 8 as a carry into the bytes before.
    ///
    /// A carry changes the byte before it and passes through bytes of 0xFF. So `rem` keeps the last
    /// byte, `ext` counts the bytes of 0xFF after it, and all of them wait for another byte.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_carry_out
    #[inline]
    fn carry_out(&mut self, c: i32) {
        if c as u32 != SYM_MAX {
            let carry: i32 = c >> SYM_BITS;
            if self.rem >= 0 {
                self.write_byte((self.rem + carry) as u32);
            }
            if self.ext > 0 {
                let sym: u32 = SYM_MAX.wrapping_add(carry as u32) & SYM_MAX;
                loop {
                    self.write_byte(sym);
                    self.ext -= 1;
                    if self.ext == 0 {
                        break;
                    }
                }
            }
            self.rem = (c as u32 & SYM_MAX) as i32;
        } else {
            self.ext += 1;
        };
    }

    /// Writes bytes if the range is too small for the next symbol.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_normalize
    #[inline]
    fn normalize_encoder(&mut self) {
        if self.rng <= CODE_BOT {
            self.write_symbols();
        }
    }

    /// Writes bytes until the range is large enough for the next symbol.
    // This loop would make the encoding functions too large to be inlined.
    #[inline(never)]
    fn write_symbols(&mut self) {
        while self.rng <= CODE_BOT {
            self.carry_out((self.val >> CODE_SHIFT) as i32);
            self.val = self.val << SYM_BITS & CODE_TOP.wrapping_sub(1);
            self.rng <<= SYM_BITS;
            self.nbits_total += SYM_BITS;
        }
    }

    /// Encodes a symbol with the cumulative frequencies `fl..fh` out of `ft`.
    ///
    /// `fl` is the sum of the frequencies before the symbol, and `fh` includes its own, so
    /// `fl < fh <= ft`. `ft` is at most 2^23. The decoder needs the frequencies before it knows the
    /// symbol, so they can depend only on what comes earlier in the packet.
    ///
    /// Upstream C: celt/entenc.c:ec_encode
    #[inline]
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_encode({}, {}, {})", fl, fh, ft);

        let r: u32 = udiv(self.rng, ft);
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add((self.rng).wrapping_sub(r.wrapping_mul(ft.wrapping_sub(fl))));
            self.rng = r.wrapping_mul(fh.wrapping_sub(fl));
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft.wrapping_sub(fh)));
        }
        self.normalize_encoder();
    }

    /// Encodes a symbol as [`Self::encode`] does for an `ft` of `1 << bits`.
    ///
    /// `bits` is at most 23.
    ///
    /// Upstream C: celt/entenc.c:ec_encode_bin
    #[inline]
    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_encode_bin({}, {}, {})", fl, fh, bits);

        let r: u32 = self.rng >> bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(
                self.rng
                    .wrapping_sub(r.wrapping_mul((1_u32 << bits).wrapping_sub(fl))),
            );
            self.rng = r.wrapping_mul(fh.wrapping_sub(fl));
        } else {
            self.rng = self
                .rng
                .wrapping_sub(r.wrapping_mul((1_u32 << bits).wrapping_sub(fh)));
        }
        self.normalize_encoder();
    }

    /// Encodes a flag that is true with the probability `1 / (1 << logp)`.
    ///
    /// `logp` is from 1 to 23.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_bit_logp
    #[inline]
    pub fn encode_bit_logp(&mut self, val: bool, logp: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_bit_logp({}, {})", i32::from(val), logp);
        let mut r: u32;

        r = self.rng;
        let l: u32 = self.val;
        let s: u32 = r >> logp;
        r = r.wrapping_sub(s);
        if val {
            self.val = l.wrapping_add(r);
        }
        self.rng = if val { s } else { r };
        self.normalize_encoder();
    }

    /// Encodes the symbol `s` of a distribution with frequencies out of `1 << ftb`.
    ///
    /// `icdf[s]` is the sum of the frequencies after the symbol `s`, so the values never increase
    /// and the last one is 0. The symbol needs a frequency above 0. `ftb` is at most 23.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_icdf
    #[inline]
    pub fn encode_icdf(&mut self, s: i32, icdf: &[u8], ftb: u32) {
        // Upstream does not know the length of `icdf`, so its dump ends at `s`.
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_icdf({}, {:?}, {})", s, &icdf[..=(s as usize)], ftb);

        let r: u32 = self.rng >> ftb;
        if s > 0 {
            self.val = self.val.wrapping_add(
                self.rng
                    .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize - 1]))),
            );
            self.rng = r.wrapping_mul(
                (i32::from(icdf[s as usize - 1]) - i32::from(icdf[s as usize])) as u32,
            );
        } else {
            self.rng = self
                .rng
                .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize])));
        }
        self.normalize_encoder();
    }

    /// Encodes the symbol `s` as [`Self::encode_icdf`] does, for frequencies of up to 16 bits.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_icdf16
    #[inline]
    #[cfg(feature = "dred")]
    pub(crate) fn encode_icdf16(&mut self, s: i32, icdf: &[u16], ftb: u32) {
        let r: u32 = self.rng >> ftb;
        if s > 0 {
            self.val = self.val.wrapping_add(
                self.rng
                    .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize - 1]))),
            );
            self.rng = r.wrapping_mul(
                (i32::from(icdf[s as usize - 1]) - i32::from(icdf[s as usize])) as u32,
            );
        } else {
            self.rng = self
                .rng
                .wrapping_sub(r.wrapping_mul(u32::from(icdf[s as usize])));
        }
        self.normalize_encoder();
    }

    /// Encodes the integer `fl` out of `ft` values with equal probabilities.
    ///
    /// `fl` is below `ft`, and `ft` is at least 2. If `ft - 1` has more than 8 bits, the highest 8
    /// are coded as a symbol and the others as raw bits.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_uint
    #[inline]
    pub fn encode_uint(&mut self, fl: u32, ft: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_uint({}, {})", fl, ft);
        debug_assert!(ft > 1);
        let last = ft.wrapping_sub(1);
        let mut ftb = ilog(last);
        if ftb > UINT_BITS {
            ftb -= UINT_BITS;
            let ft = (last >> ftb).wrapping_add(1);
            let high = fl >> ftb;
            self.encode(high, high.wrapping_add(1), ft);
            self.encode_bits(fl & (1_u32 << ftb).wrapping_sub(1), ftb as u32);
        } else {
            self.encode(fl, fl.wrapping_add(1), ft);
        }
    }

    /// Writes the lowest `bits` bits of `fl` as raw bits to the end of the buffer.
    ///
    /// `bits` is from 1 to 25, and all higher bits of `fl` are 0.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_bits
    #[inline]
    pub fn encode_bits(&mut self, fl: u32, bits: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_bits({}, {})", fl, bits);
        let mut window: Window;
        let mut used: i32;
        window = self.end_window;
        used = self.nend_bits;
        debug_assert!(bits > 0);
        if (used as u32).wrapping_add(bits) > WINDOW_SIZE as u32 {
            loop {
                self.write_byte_at_end(window & SYM_MAX);
                window >>= SYM_BITS;
                used -= SYM_BITS;
                if used < SYM_BITS {
                    break;
                }
            }
        }
        window |= fl << used;
        used = (used as u32).wrapping_add(bits) as i32;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total = (self.nbits_total as u32).wrapping_add(bits) as i32;
    }

    /// Overwrites the first `nbits` bits of the packet with the lowest bits of `val`.
    ///
    /// This is for flags at the start whose values are known only after later symbols. The decoder
    /// reads the highest bit of `val` first. `nbits` is at most 8, and all of these bits must be
    /// coded already with probabilities that are powers of two. If fewer bits are coded, this sets
    /// the error, but it cannot check the probabilities.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_patch_initial_bits
    pub fn patch_initial_bits(&mut self, val: u32, nbits: u32) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_patch_initial_bits({}, {})", val, nbits);

        debug_assert!(nbits <= 8);
        let shift: i32 = (SYM_BITS as u32).wrapping_sub(nbits) as i32;
        let mask: u32 = ((((1) << nbits) - 1) << shift) as u32;
        if self.offs > 0 {
            match self.buf.first_mut() {
                Some(byte) => *byte = (u32::from(*byte) & !mask | val << shift) as u8,
                None => self.error = true,
            }
        } else if self.rem >= 0 {
            self.rem = (self.rem as u32 & !mask | val << shift) as i32;
        } else if self.rng <= CODE_TOP >> nbits {
            self.val = self.val & !(mask << CODE_SHIFT) | val << (CODE_SHIFT + shift);
        } else {
            self.error = true;
        };
    }

    /// Shortens the buffer to `new_size` bytes and moves the raw bits to its new end.
    ///
    /// All bytes written so far have to fit into the new size.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_shrink
    pub(crate) fn shrink(&mut self, new_size: usize) {
        #[cfg(feature = "ent-dump")]
        eprintln!("ec_enc_shrink({})", new_size);
        debug_assert!(self.offs + self.end_offs <= new_size);

        let end = self.buf.len() - self.end_offs;
        self.buf.copy_within(end.., new_size - self.end_offs);
        self.buf = &mut mem::take(&mut self.buf)[..new_size];
    }

    /// Shortens the input of a decoder to `new_size` bytes.
    pub(crate) fn truncate(&mut self, new_size: usize) {
        self.input = &self.input[..new_size];
    }

    /// Shrinks the buffer to `new_size` bytes and moves it `front` bytes up in memory.
    ///
    /// Returns the bytes before and after the moved buffer.
    #[cfg(feature = "qext")]
    pub(crate) fn shrink_and_move(
        &mut self,
        new_size: usize,
        front: usize,
    ) -> (&'a mut [u8], &'a mut [u8]) {
        let end = self.buf.len() - self.end_offs;
        self.buf.copy_within(end.., new_size - self.end_offs);
        self.buf.copy_within(..new_size, front);
        let (before, rest) = mem::take(&mut self.buf).split_at_mut(front);
        let (buf, after) = rest.split_at_mut(new_size);
        self.buf = buf;
        (before, after)
    }

    /// Writes the bits that wait in the state, and sets the unused bytes of the buffer to 0.
    ///
    /// The symbols decode correctly whatever bits follow them. The last raw bits can share a byte
    /// with them. If the raw bits do not fit, this sets the error.
    ///
    /// Upstream C: celt/entenc.c:ec_enc_done
    pub fn finish(&mut self) {
        let mut window: Window;
        let mut used: i32;
        let mut msk: u32;
        let mut end: u32;
        let mut l: i32;
        // All values with the highest `l` bits of `end` are in the range.
        l = CODE_BITS - ilog(self.rng);
        msk = CODE_TOP.wrapping_sub(1) >> l;
        end = (self.val).wrapping_add(msk) & !msk;
        if end | msk >= (self.val).wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = (self.val).wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> CODE_SHIFT) as i32);
            end = end << SYM_BITS & CODE_TOP.wrapping_sub(1);
            l -= SYM_BITS;
        }
        // This writes the bytes that wait for a carry. The 0 stays behind in `rem`.
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        window = self.end_window;
        used = self.nend_bits;
        while used >= SYM_BITS {
            self.write_byte_at_end(window & SYM_MAX);
            window >>= SYM_BITS;
            used -= SYM_BITS;
        }
        if !self.error {
            let end = self.buf.len() - self.end_offs;
            self.buf[self.offs..end].fill(0);
            if used > 0 {
                // Raw bits already fill the whole buffer.
                if end == 0 {
                    self.error = true;
                } else {
                    // If the last byte has symbols, only its lowest `l` bits are free.
                    l = -l;
                    if self.offs >= end && l < used {
                        window &= (((1) << l) - 1) as u32;
                        self.error = true;
                    }
                    self.buf[end - 1] |= window as u8;
                }
            }
        }

        #[cfg(feature = "ent-dump")]
        eprintln!(
            "ec_enc_done(): {}",
            self.buf
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
    }
}

/// The state of a [`RangeCoder`] without its buffer.
///
/// Upstream C: (no direct C equivalent — Rust-only save/restore helper)
#[derive(Default, Copy, Clone, Debug)]
pub struct RangeCoderSnapshot {
    end_offs: usize,
    end_window: Window,
    nend_bits: i32,
    nbits_total: i32,
    offs: usize,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    error: bool,
}
