//! Range coder, the entropy coder of all Opus layers.
//!
//! This is an entropy coder based upon "Range encoding: an algorithm for
//! removing redundancy from a digitised message" by G. N. N. Martin (1979),
//! which is itself a rediscovery of the FIFO arithmetic code introduced by
//! "Source coding algorithms for fast data compression" by R. C. Pasco (1976).
//! It is very similar to arithmetic encoding, except that encoding is done with
//! digits in any base, instead of with bits, and so it is faster when using
//! larger bases (i.e. a byte).
//!
//! End of stream is handled by writing out the smallest number of bits that
//! ensures that the stream will be correctly decoded regardless of the value of
//! any subsequent bits. [`RangeCoder::tell`] can be used to determine how many
//! bits were needed to decode all the symbols thus far. Other data can be
//! packed in the remaining bits of the input buffer.
// Upstream C: `celt/entcode.c`
// Upstream C: `celt/entcode.h`
// Upstream C: `celt/entdec.c`
// Upstream C: `celt/entenc.c`
// Upstream C: `celt/mfrngcod.h`

#![forbid(unsafe_code)]

#[cfg(feature = "ent-dump")]
use alloc::{format, string::String};
use core::mem;
#[cfg(feature = "ent-dump")]
use std::eprintln;

use crate::celt::math::{ilog, udiv};

/// The number of bits to output at a time.
// Upstream C: celt/mfrngcod.h:EC_SYM_BITS
const SYM_BITS: i32 = 8;

/// The total number of bits in each of the state registers, `val` and `rng` of [`RangeCoder`].
// Upstream C: celt/mfrngcod.h:EC_CODE_BITS
const CODE_BITS: i32 = 32;

/// The maximum symbol value.
// Upstream C: celt/mfrngcod.h:EC_SYM_MAX
const SYM_MAX: u32 = (1_u32 << SYM_BITS).wrapping_sub(1);

/// The bits to shift by to move a symbol into the high-order position.
// Upstream C: celt/mfrngcod.h:EC_CODE_SHIFT
const CODE_SHIFT: i32 = CODE_BITS - SYM_BITS - 1;

/// The carry bit of the high-order range symbol.
///
/// This is also the largest size of the range.
// Upstream C: celt/mfrngcod.h:EC_CODE_TOP
const CODE_TOP: u32 = 1_u32 << (CODE_BITS - 1);

/// The low-order bit of the high-order range symbol.
///
/// A range of at most this size is too small for the next symbol.
// Upstream C: celt/mfrngcod.h:EC_CODE_BOT
const CODE_BOT: u32 = CODE_TOP >> SYM_BITS;

/// The number of bits available for the last, partial symbol in the code field.
///
/// A decoder has already used this many high bits of the last byte read.
// Upstream C: celt/mfrngcod.h:EC_CODE_EXTRA
const CODE_EXTRA: i32 = (CODE_BITS - 2) % SYM_BITS + 1;

/// The number of bits to use for the range-coded part of unsigned integers.
// Upstream C: celt/entcode.h:EC_UINT_BITS
const UINT_BITS: i32 = 8;

// Upstream C: celt/entcode.h:EC_WINDOW_SIZE
const WINDOW_SIZE: i32 = size_of::<Window>() as i32 * 8;

/// The resolution of fractional-precision bit usage measurements, i.e. 3 for 1/8th bits.
// Upstream C: celt/entcode.h:BITRES
pub(crate) const BITRES: i32 = 3;

/// The raw bits on the way to or from the buffer.
///
/// This must be at least 32 bits, because up to 25 bits are added to as many as
/// 7. If you have fast arithmetic on a larger type, you can speed up the
/// decoder by using it here.
// Upstream C: celt/entcode.h:ec_window
type Window = u32;

/// Whether a function that shares its code between encoder and decoder writes or reads symbols.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Direction {
    Encode,
    Decode,
}

/// The entropy encoder/decoder context.
///
/// The same structure is used for both, so that common functions like
/// [`Self::tell`] can be used on either one.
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
// Upstream C: celt/entcode.h:ec_ctx
#[derive(derive_more::Debug)]
pub struct RangeCoder<'a> {
    /// The bytes to decode. Empty in an encoder.
    #[debug(skip)]
    input: &'a [u8],
    /// The bytes to encode to. Empty in a decoder, where writing sets `error`.
    #[debug(skip)]
    buf: &'a mut [u8],
    /// The offset from the end at which the last byte containing raw bits was read or written.
    end_offs: usize,
    /// The bits that will be read from or written at the end, the next ones at the lowest position.
    end_window: Window,
    /// The number of valid bits in `end_window`.
    nend_bits: i32,
    /// The number of bits used so far plus the number of bits in `rng`.
    nbits_total: i32,
    /// The offset at which the next range coder byte will be read or written.
    offs: usize,
    /// The number of values in the current range.
    rng: u32,
    /// In an encoder, the low end of the current range.
    ///
    /// In a decoder, the difference between the top of the current range and
    /// the input value, minus one.
    val: u32,
    /// In an encoder, the number of outstanding carry propagating symbols, all 0xFF, after `rem`.
    ///
    /// In a decoder, the saved normalization factor from [`Self::decode`], the
    /// number of values in the range for a frequency of 1.
    ext: u32,
    /// In an encoder, the buffered symbol, awaiting carry propagation, or -1 before the first one.
    ///
    /// In a decoder, the last symbol read. Its lowest bit is not used yet.
    rem: i32,
    error: bool,
}

impl<'a> RangeCoder<'a> {
    /// Initializes an encoder with the buffer to store output bytes in.
    ///
    /// The raw bits go to the end of `buf`, so it has the length of the packet.
    // Upstream C: celt/entenc.c:ec_enc_init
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

    /// Initializes a decoder with the input buffer to use.
    ///
    /// `input` needs the exact length of the packet, because the raw bits start at its end.
    // Upstream C: celt/entdec.c:ec_dec_init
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

    /// Returns whether an error occurred.
    ///
    /// An encoder fails if its buffer is too small, or if [`Self::patch_initial_bits`] finds too
    /// few bits. A decoder fails if [`Self::decode_uint`] reads a value past the limit.
    // Upstream C: celt/entcode.h:ec_get_error (macro in C)
    #[inline]
    #[must_use]
    pub fn error(&self) -> bool {
        self.error
    }

    /// Returns the number of values in the current range.
    ///
    /// After the last symbol this is the final range of the packet.
    #[inline]
    #[must_use]
    pub fn rng(&self) -> u32 {
        self.rng
    }

    /// Returns the number of bytes used at the front of the packet.
    // Upstream C: celt/entcode.h:ec_range_bytes
    #[inline]
    #[must_use]
    pub fn range_bytes(&self) -> usize {
        self.offs
    }

    /// Returns the buffer of an encoder, with the coded bytes first and the raw bits last.
    // Upstream C: celt/entcode.h:ec_get_buffer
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

    /// Returns the number of bits "used" by the encoded or decoded symbols so far.
    ///
    /// This same number can be computed in either the encoder or the decoder,
    /// and is suitable for making coding decisions. It will always be slightly
    /// larger than the exact value, because all rounding error is in the
    /// positive direction. A newly initialized encoder or decoder claims to
    /// have used 1 bit.
    // Upstream C: celt/entcode.h:ec_tell (macro in C)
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

    /// Returns the number of bits "used" by the encoded or decoded symbols so far, in 1/8th bits.
    ///
    /// This same number can be computed in either the encoder or the decoder,
    /// and is suitable for making coding decisions. It will always be slightly
    /// larger than the exact value, because all rounding error is in the
    /// positive direction.
    ///
    /// This takes advantage of the low (1/8 bit) resolution to use just a
    /// linear function followed by a lookup to determine the exact transition
    /// thresholds.
    // Upstream C: celt/entcode.c:ec_tell_frac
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
    // Upstream C: celt/entdec.c:ec_read_byte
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
    // Upstream C: celt/entdec.c:ec_read_byte_from_end
    #[inline]
    fn read_byte_from_end(&mut self) -> i32 {
        if self.end_offs < self.input.len() {
            self.end_offs += 1;

            i32::from(self.input[self.input.len() - self.end_offs])
        } else {
            0
        }
    }

    /// Normalizes `val` and `rng` so that `rng` lies entirely in the high-order symbol.
    ///
    /// This reads bytes until the range is large enough for the next symbol.
    // Upstream C: celt/entdec.c:ec_dec_normalize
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

    /// Calculates the cumulative frequency for the next symbol.
    ///
    /// This can then be fed into the probability model to determine what that
    /// symbol is, and the additional frequency information required to advance
    /// to the next symbol. This function cannot be called more than once
    /// without a corresponding call to [`Self::update_decoder`], or decoding
    /// will not proceed correctly.
    ///
    /// `ft` is the total frequency of the symbols in the alphabet the next
    /// symbol was encoded with. If the cumulative frequency of all the symbols
    /// before the one that was encoded was `fl`, and the cumulative frequency
    /// of all the symbols up to and including the one encoded is `fh`, then the
    /// returned value will fall in the range `fl..fh`.
    // Upstream C: celt/entdec.c:ec_decode
    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        self.ext = udiv(self.rng, ft);
        let s: u32 = (self.val).wrapping_div(self.ext);

        ft.wrapping_sub(s.wrapping_add(1).wrapping_add(
            ft.wrapping_sub(s.wrapping_add(1)) & -i32::from(ft < s.wrapping_add(1)) as u32,
        ))
    }

    /// Returns the result of [`Self::decode`] with an `ft` of `1 << bits`.
    ///
    /// `bits` is at most 23.
    // Upstream C: celt/entdec.c:ec_decode_bin
    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        self.ext = self.rng >> bits;
        let s: u32 = (self.val).wrapping_div(self.ext);

        (1_u32 << bits).wrapping_sub(s.wrapping_add(1).wrapping_add(
            (1_u32 << bits).wrapping_sub(s.wrapping_add(1))
                & -i32::from(1_u32 << bits < s.wrapping_add(1)) as u32,
        ))
    }

    /// Advances the decoder past the next symbol using the frequencies it was encoded with.
    ///
    /// Exactly one call to [`Self::decode`] or [`Self::decode_bin`] must have
    /// been made so that all necessary intermediate calculations are performed.
    ///
    /// `fl` is the cumulative frequency of all symbols that come before the
    /// symbol decoded, and `fh` that of all symbols up to and including the
    /// symbol decoded. Together they define the range `fl..fh` in which the
    /// value returned by that call must fall. `ft` must be the same as passed
    /// to that call.
    // Upstream C: celt/entdec.c:ec_dec_update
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

    /// Decodes a bit that has a `1 / (1 << logp)` probability of being a one.
    ///
    /// `logp` is from 1 to 23.
    // Upstream C: celt/entdec.c:ec_dec_bit_logp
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

    /// Decodes a symbol given an "inverse" CDF table.
    ///
    /// No call to [`Self::update_decoder`] is necessary after this call. `icdf`
    /// and `ftb` are the same as in [`Self::encode_icdf`].
    // Upstream C: celt/entdec.c:ec_dec_icdf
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

    /// Decodes a symbol given an "inverse" CDF table of 16-bit values.
    ///
    /// No call to [`Self::update_decoder`] is necessary after this call. `icdf`
    /// and `ftb` are the same as in [`Self::encode_icdf16`].
    // Upstream C: celt/entdec.c:ec_dec_icdf16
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

    /// Extracts a raw unsigned integer with a non-power-of-2 range from the stream.
    ///
    /// The bits must have been encoded with [`Self::encode_uint`]. No call to
    /// [`Self::update_decoder`] is necessary after this call. `ft` is the
    /// number of integers that can be decoded (one more than the max). This
    /// must be at least 2.
    ///
    /// If the packet holds a value of `ft` or more, this sets the error and returns `ft - 1`.
    // Upstream C: celt/entdec.c:ec_dec_uint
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

    /// Extracts a sequence of raw bits from the stream.
    ///
    /// The bits must have been encoded with [`Self::encode_bits`]. No call to
    /// [`Self::update_decoder`] is necessary after this call. `bits` is the
    /// number of bits to extract. This must be between 0 and 25, inclusive.
    // Upstream C: celt/entdec.c:ec_dec_bits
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
    // Upstream C: celt/entenc.c:ec_write_byte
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
    // Upstream C: celt/entenc.c:ec_write_byte_at_end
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

    /// Outputs a symbol, with a carry bit.
    ///
    /// The lowest 8 bits of `c` are the symbol, and bit 8 is the carry. If
    /// there is a potential to propagate a carry over several symbols, they are
    /// buffered until it can be determined whether or not an actual carry will
    /// occur. `rem` keeps the last symbol before them, and `ext` counts them,
    /// because all of them are 0xFF.
    ///
    /// If the counter for the buffered symbols overflows, then the stream
    /// becomes undecodable. This gives a theoretical limit of a few billion
    /// symbols in a single packet. The alternative is to truncate the range in
    /// order to force a carry, but requires similar carry tracking in the
    /// decoder, needlessly slowing it down.
    // Upstream C: celt/entenc.c:ec_enc_carry_out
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

    /// Outputs some bits and rescales the range if it is too small.
    // Upstream C: celt/entenc.c:ec_enc_normalize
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

    /// Encodes a symbol given its frequency information.
    ///
    /// The frequency information must be discernible by the decoder, assuming
    /// it has read only the previous symbols from the stream. It is allowable
    /// to change the frequency information, or even the entire source alphabet,
    /// so long as the decoder can tell from the context of the previously
    /// encoded information that it is supposed to do so as well.
    ///
    /// `fl` is the cumulative frequency of all symbols that come before the one
    /// to be encoded, and `fh` that of all symbols up to and including the one
    /// to be encoded. Together they define the range `fl..fh` in which the
    /// decoded value will fall. `ft` is the sum of the frequencies of all the
    /// symbols, at most 2^23, and `fl < fh <= ft`.
    // Upstream C: celt/entenc.c:ec_encode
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

    /// Encodes a symbol as [`Self::encode`] does with an `ft` of `1 << bits`.
    ///
    /// `bits` is at most 23.
    // Upstream C: celt/entenc.c:ec_encode_bin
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

    /// Encodes a bit that has a `1 / (1 << logp)` probability of being a one.
    ///
    /// `logp` is from 1 to 23.
    // Upstream C: celt/entenc.c:ec_enc_bit_logp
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

    /// Encodes a symbol given an "inverse" CDF table.
    ///
    /// `s` is the index of the symbol to encode. `icdf` is the "inverse" CDF,
    /// such that symbol `s` falls in the range
    /// `ft - icdf[s - 1]..ft - icdf[s]`, which starts at 0 for the first
    /// symbol, and where `ft` is `1 << ftb`. The values must be monotonically
    /// non-increasing, and the last value must be 0. The range of the symbol
    /// must not be empty.
    ///
    /// `ftb` is the number of bits of precision in the cumulative distribution,
    /// at most 23.
    // Upstream C: celt/entenc.c:ec_enc_icdf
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

    /// Encodes a symbol given an "inverse" CDF table of 16-bit values.
    ///
    /// The parameters are those of [`Self::encode_icdf`].
    // Upstream C: celt/entenc.c:ec_enc_icdf16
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

    /// Encodes a raw unsigned integer in the stream.
    ///
    /// `fl` is the integer to encode. `ft` is the number of integers that can
    /// be encoded (one more than the max). This must be at least 2. If `ft - 1`
    /// has more than 8 bits, the highest 8 are coded as a symbol and the others
    /// as raw bits.
    // Upstream C: celt/entenc.c:ec_enc_uint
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

    /// Encodes a sequence of raw bits in the stream.
    ///
    /// `fl` holds the bits to encode, and all higher bits of it are 0. `bits`
    /// is the number of bits to encode. This must be between 1 and 25,
    /// inclusive.
    // Upstream C: celt/entenc.c:ec_enc_bits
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

    /// Overwrites a few bits at the very start of a stream, after they have already been encoded.
    ///
    /// This makes it possible to have a few flags up front, where it is easy
    /// for decoders to access them without parsing the whole stream, even if
    /// their values are not determined until late in the encoding process,
    /// without having to buffer all the intermediate symbols in the encoder.
    ///
    /// In order for this to work, at least `nbits` bits must have already been
    /// encoded using probabilities that are an exact power of two. If fewer
    /// bits are encoded, this sets the error, but it cannot check this latter
    /// condition.
    ///
    /// `val` holds the bits to encode in the least `nbits` significant bits.
    /// They will be decoded in order from most-significant to least. `nbits` is
    /// the number of bits to overwrite. This must be no more than 8.
    // Upstream C: celt/entenc.c:ec_enc_patch_initial_bits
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

    /// Compacts the data to fit in the target size.
    ///
    /// This moves the raw bits at the end of the current buffer so they are at
    /// the end of the new buffer size. `new_size` is the number of bytes in the
    /// new buffer. This must be large enough to contain the bits already
    /// written, and must be no larger than the existing size.
    // Upstream C: celt/entenc.c:ec_enc_shrink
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

    /// Indicates that there are no more symbols to encode.
    ///
    /// All remaining output bytes are flushed to the output buffer, and any
    /// excess space is cleared. This outputs the minimum number of bits that
    /// ensures that the symbols encoded thus far will be decoded correctly
    /// regardless of the bits that follow. The last raw bits can share a byte
    /// with them. If they do not fit, this sets the error.
    ///
    /// The encoder cannot be used again after this call.
    // Upstream C: celt/entenc.c:ec_enc_done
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
// Upstream C: (no direct C equivalent — Rust-only save/restore helper)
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
