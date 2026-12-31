//! Packs variable sized words into an octet stream.

use alloc::vec::Vec;
use core::marker::PhantomData;

use crate::{BitWriteError, OutOfMemory};

const BUFFER_INCREMENT: usize = 256;

mod order {
    #[allow(
        unnameable_types,
        reason = "keeps other crates from adding a bit order"
    )]
    pub trait Sealed {
        /// Returns the bytes with the low `bits` bits of `value` behind `endbit` free bits.
        ///
        /// All other bits are zero. `endbit` is below 8, and `bits` is at most 32.
        #[must_use]
        fn pack(value: u32, bits: u32, endbit: u32) -> [u8; 8];

        /// Returns the `bits` bits behind the first `endbit` bits of `bytes`.
        #[must_use]
        fn unpack(bytes: [u8; 8], bits: u32, endbit: u32) -> u32;

        /// Returns `byte` with only its first `bits` bits. `bits` is at most 8.
        #[must_use]
        fn keep_first(byte: u8, bits: u32) -> u8;
    }
}

/// The order in which bits fill a byte, [`Lsb`] or [`Msb`].
pub trait BitOrder: Copy + order::Sealed {}

/// Bits fill a byte from the least significant bit on, as in Vorbis.
///
/// If we write a word but read individual bits, then we'll read the lsb first.
#[derive(Clone, Copy, Debug)]
pub struct Lsb;

/// Bits fill a byte from the most significant bit on, as in Theora.
///
/// If we write a word but read individual bits, then we'll read the msb first.
#[derive(Clone, Copy, Debug)]
pub struct Msb;

impl BitOrder for Lsb {}
impl BitOrder for Msb {}

// Upstream C: libogg/src/bitwise.c:mask
#[must_use]
const fn mask(bits: u32) -> u64 {
    (1 << bits) - 1
}

impl order::Sealed for Lsb {
    // Upstream C: libogg/src/bitwise.c:oggpack_write
    fn pack(value: u32, bits: u32, endbit: u32) -> [u8; 8] {
        ((u64::from(value) & mask(bits)) << endbit).to_le_bytes()
    }

    // Upstream C: libogg/src/bitwise.c:oggpack_look
    fn unpack(bytes: [u8; 8], bits: u32, endbit: u32) -> u32 {
        ((u64::from_le_bytes(bytes) >> endbit) & mask(bits)) as u32
    }

    // Upstream C: libogg/src/bitwise.c:oggpack_writetrunc
    fn keep_first(byte: u8, bits: u32) -> u8 {
        byte & mask(bits) as u8
    }
}

impl order::Sealed for Msb {
    // Upstream C: libogg/src/bitwise.c:oggpackB_write
    fn pack(value: u32, bits: u32, endbit: u32) -> [u8; 8] {
        (u64::from(value) & mask(bits))
            .rotate_right(endbit + bits)
            .to_be_bytes()
    }

    // Upstream C: libogg/src/bitwise.c:oggpackB_look
    fn unpack(bytes: [u8; 8], bits: u32, endbit: u32) -> u32 {
        (u64::from_be_bytes(bytes).rotate_left(endbit + bits) & mask(bits)) as u32
    }

    // Upstream C: libogg/src/bitwise.c:oggpackB_writetrunc
    fn keep_first(byte: u8, bits: u32) -> u8 {
        byte & !(mask(8 - bits) as u8)
    }
}

/// Packs variable sized words into an octet stream.
///
/// A writer that encounters an error clears its internal state and releases any
/// in-use memory. Every later write returns the same error, so it is enough to
/// check the last one.
///
/// # Example
///
/// ```
/// use moggy::{BitReader, BitWriter, Lsb};
///
/// let mut writer = BitWriter::<Lsb>::new();
/// writer.write_bits(5, 3)?;
/// writer.write_bits(1000, 10)?;
/// assert_eq!(writer.bit_len(), 13);
///
/// let mut reader = BitReader::<Lsb>::new(writer.as_bytes());
/// assert_eq!(reader.read_bits(3), Some(5));
/// assert_eq!(reader.read_bits(10), Some(1000));
/// assert_eq!(reader.read_bits(4), None);
/// # Ok::<(), moggy::BitWriteError>(())
/// ```
// Upstream C: libogg/include/ogg/ogg.h:oggpack_buffer
#[derive(Clone, derive_more::Debug)]
#[doc(alias = "oggpack_buffer")]
pub struct BitWriter<O> {
    /// As in C, the bytes behind the end keep their old content.
    #[debug("{} bytes", buffer.len())]
    buffer: Vec<u8>,
    endbyte: usize,
    endbit: u32,
    /// The buffer is empty exactly if there is an error.
    error: Option<BitWriteError>,
    #[debug(skip)]
    order: PhantomData<O>,
}

impl<O: BitOrder> Default for BitWriter<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: BitOrder> BitWriter<O> {
    /// Initializes a buffer for writing.
    ///
    /// If there is no memory for it, the first write returns the error.
    // Upstream C: libogg/src/bitwise.c:oggpack_writeinit
    #[doc(alias = "oggpack_writeinit")]
    #[doc(alias = "oggpackB_writeinit")]
    #[must_use]
    pub fn new() -> Self {
        let mut writer = Self {
            buffer: Vec::new(),
            endbyte: 0,
            endbit: 0,
            error: None,
            order: PhantomData,
        };
        // An error stays in the writer.
        let _ = writer.expand(BUFFER_INCREMENT);
        writer
    }

    /// Resets the contents to their original state but does not free the memory used.
    ///
    /// An error stays.
    // Upstream C: libogg/src/bitwise.c:oggpack_reset
    #[doc(alias = "oggpack_reset")]
    #[doc(alias = "oggpackB_reset")]
    pub fn clear(&mut self) {
        if let Some(first) = self.buffer.first_mut() {
            *first = 0;
        }
        self.endbyte = 0;
        self.endbit = 0;
    }

    /// Writes the low `bits` bits of `value`. Only 32 bits can be written at a time.
    ///
    /// # Errors
    ///
    /// Returns [`BitWriteError::TooManyBits`] if `bits` is above 32, and
    /// [`BitWriteError::OutOfMemory`] if the buffer cannot grow.
    // Upstream C: libogg/src/bitwise.c:oggpack_write, libogg/src/bitwise.c:oggpackB_write
    #[doc(alias = "oggpack_write")]
    #[doc(alias = "oggpackB_write")]
    pub fn write_bits(&mut self, value: u32, bits: u32) -> Result<(), BitWriteError> {
        if bits > 32 {
            return self.fail(BitWriteError::TooManyBits);
        }
        if self.endbyte + 4 >= self.buffer.len() {
            self.expand(self.buffer.len() + BUFFER_INCREMENT)?;
        }
        let [first, rest @ ..] = O::pack(value, bits, self.endbit);
        let end = self.endbit + bits;
        let full_bytes = (end / 8) as usize;
        if let Some([to_first, to_rest @ ..]) = self.buffer.get_mut(self.endbyte..) {
            *to_first |= first;
            for (to, byte) in to_rest.iter_mut().zip(rest).take(full_bytes) {
                *to = byte;
            }
        }
        self.endbyte += full_bytes;
        self.endbit = end % 8;
        Ok(())
    }

    /// Pads the stream with zeros out to the next byte boundary.
    ///
    /// # Errors
    ///
    /// Returns [`BitWriteError::OutOfMemory`] if the buffer cannot grow.
    // Upstream C: libogg/src/bitwise.c:oggpack_writealign, libogg/src/bitwise.c:oggpackB_writealign
    #[doc(alias = "oggpack_writealign")]
    #[doc(alias = "oggpackB_writealign")]
    pub fn align(&mut self) -> Result<(), BitWriteError> {
        self.check()?;
        match self.endbit {
            0 => Ok(()),
            endbit => self.write_bits(0, 8 - endbit),
        }
    }

    /// Copies the first `bits` bits of `source`.
    ///
    /// # Errors
    ///
    /// Returns [`BitWriteError::TooManyBits`] if `source` has fewer bits, and
    /// [`BitWriteError::OutOfMemory`] if the buffer cannot grow.
    // Upstream C: libogg/src/bitwise.c:oggpack_writecopy_helper
    #[doc(alias = "oggpack_writecopy")]
    #[doc(alias = "oggpackB_writecopy")]
    pub fn copy_bits(&mut self, source: &[u8], bits: u64) -> Result<(), BitWriteError> {
        let trailing_bits = (bits % 8) as u32;
        let whole_bytes = usize::try_from(bits / 8).ok();
        let Some((whole, rest)) = whole_bytes.and_then(|bytes| source.split_at_checked(bytes))
        else {
            return self.fail(BitWriteError::TooManyBits);
        };
        let Some(trailing) = BitReader::<O>::new(rest).peek_bits(trailing_bits) else {
            return self.fail(BitWriteError::TooManyBits);
        };

        // Expand storage up-front.
        let end = self.endbyte + whole.len() + ((self.endbit + trailing_bits) / 8) as usize;
        if end >= self.buffer.len() {
            self.expand(end + BUFFER_INCREMENT)?;
        }

        // Copy whole octets.
        if self.endbit > 0 {
            for &byte in whole {
                self.write_bits(byte.into(), 8)?;
            }
        } else {
            let to = self.buffer.get_mut(self.endbyte..).unwrap_or_default();
            if let Some((to, [next, ..])) = to.split_at_mut_checked(whole.len()) {
                to.copy_from_slice(whole);
                *next = 0;
            }
            self.endbyte += whole.len();
        }

        // Copy trailing bits.
        if trailing_bits > 0 {
            self.write_bits(trailing, trailing_bits)?;
        }
        Ok(())
    }

    /// Truncates or extends an already written-to stream to `bits` bits.
    ///
    /// If this is more than [`bit_len`](Self::bit_len), the end moves forward. The
    /// additional bits are zero, or those that were there before an earlier call
    /// of `set_bit_len` or [`clear`](Self::clear).
    ///
    /// # Errors
    ///
    /// Returns [`BitWriteError::TooManyBits`] if the end would be behind the
    /// buffer, which is at least as long as the longest stream so far.
    // Upstream C: libogg/src/bitwise.c:oggpack_writetrunc, libogg/src/bitwise.c:oggpackB_writetrunc
    #[doc(alias = "oggpack_writetrunc")]
    #[doc(alias = "oggpackB_writetrunc")]
    pub fn set_bit_len(&mut self, bits: u64) -> Result<(), BitWriteError> {
        let endbyte = usize::try_from(bits / 8).unwrap_or(usize::MAX);
        let Some(last) = self.buffer.get_mut(endbyte) else {
            return self.fail(BitWriteError::TooManyBits);
        };
        self.endbyte = endbyte;
        self.endbit = (bits % 8) as u32;
        *last = O::keep_first(*last, self.endbit);
        Ok(())
    }

    /// Returns the total number of bytes, including an incomplete last one.
    // Upstream C: libogg/src/bitwise.c:oggpack_bytes
    #[doc(alias = "oggpack_bytes")]
    #[doc(alias = "oggpackB_bytes")]
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.endbyte + self.endbit.div_ceil(8) as usize
    }

    /// Returns the total number of bits.
    // Upstream C: libogg/src/bitwise.c:oggpack_bits
    #[doc(alias = "oggpack_bits")]
    #[doc(alias = "oggpackB_bits")]
    #[must_use]
    pub const fn bit_len(&self) -> u64 {
        self.endbyte as u64 * 8 + self.endbit as u64
    }

    /// Returns the bytes. The free bits of an incomplete last one are zero.
    // Upstream C: libogg/src/bitwise.c:oggpack_get_buffer
    #[doc(alias = "oggpack_get_buffer")]
    #[doc(alias = "oggpackB_get_buffer")]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.buffer.get(..self.byte_len()).unwrap_or_default()
    }

    // Upstream C: libogg/src/bitwise.c:oggpack_writecheck
    fn check(&self) -> Result<(), BitWriteError> {
        self.error.map_or(Ok(()), Err)
    }

    /// Frees the buffer and returns the first error.
    // Upstream C: libogg/src/bitwise.c:oggpack_writeclear
    fn fail(&mut self, error: BitWriteError) -> Result<(), BitWriteError> {
        self.buffer = Vec::new();
        self.endbyte = 0;
        self.endbit = 0;
        Err(*self.error.get_or_insert(error))
    }

    fn expand(&mut self, len: usize) -> Result<(), BitWriteError> {
        self.check()?;
        let additional = len.saturating_sub(self.buffer.len());
        if self.buffer.try_reserve(additional).is_err() {
            return self.fail(OutOfMemory.into());
        }
        self.buffer.resize(len, 0);
        Ok(())
    }
}

/// Reads variable sized words from an octet stream.
///
/// [`BitWriter`] has an example.
// Upstream C: libogg/include/ogg/ogg.h:oggpack_buffer
#[derive(Clone, Copy, derive_more::Debug)]
#[doc(alias = "oggpack_buffer")]
pub struct BitReader<'a, O> {
    #[debug("{} bytes", buffer.len())]
    buffer: &'a [u8],
    /// This is never behind the end of the buffer.
    endbyte: usize,
    endbit: u32,
    #[debug(skip)]
    order: PhantomData<O>,
}

impl<'a, O: BitOrder> BitReader<'a, O> {
    /// Takes an ordinary buffer and prepares it for reading.
    // Upstream C: libogg/src/bitwise.c:oggpack_readinit
    #[doc(alias = "oggpack_readinit")]
    #[doc(alias = "oggpackB_readinit")]
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self {
            buffer: bytes,
            endbyte: 0,
            endbit: 0,
            order: PhantomData,
        }
    }

    /// Looks at the next `bits` bits without advancing the location pointer.
    ///
    /// Returns `None` if fewer bits are left, or if `bits` is above 32.
    // Upstream C: libogg/src/bitwise.c:oggpack_look, libogg/src/bitwise.c:oggpackB_look
    #[doc(alias = "oggpack_look")]
    #[doc(alias = "oggpackB_look")]
    #[doc(alias = "oggpack_look1")]
    #[doc(alias = "oggpackB_look1")]
    #[must_use]
    pub fn peek_bits(&self, bits: u32) -> Option<u32> {
        if bits > 32 {
            return None;
        }
        let rest = self.buffer.get(self.endbyte..)?;
        let bytes = if let Some(bytes) = rest.first_chunk() {
            *bytes
        } else {
            // Not the main path.
            if (self.endbit + bits).div_ceil(8) as usize > rest.len() {
                return None;
            }
            let mut bytes = [0; 8];
            for (to, &byte) in bytes.iter_mut().zip(rest) {
                *to = byte;
            }
            bytes
        };
        Some(O::unpack(bytes, bits, self.endbit))
    }

    /// Reads the next `bits` bits and advances the location pointer.
    ///
    /// Returns `None` if fewer bits are left, or if `bits` is above 32. Then every
    /// later read returns `None` too.
    // Upstream C: libogg/src/bitwise.c:oggpack_read, libogg/src/bitwise.c:oggpackB_read
    #[doc(alias = "oggpack_read")]
    #[doc(alias = "oggpackB_read")]
    #[doc(alias = "oggpack_read1")]
    #[doc(alias = "oggpackB_read1")]
    pub fn read_bits(&mut self, bits: u32) -> Option<u32> {
        let value = self.peek_bits(bits);
        if value.is_some() {
            self.skip_bits(bits.into());
        } else {
            self.overflow();
        }
        value
    }

    /// Advances the location pointer by `bits` bits without reading any data.
    ///
    /// If fewer bits are left, every later read returns `None`.
    // Upstream C: libogg/src/bitwise.c:oggpack_adv
    #[doc(alias = "oggpack_adv")]
    #[doc(alias = "oggpackB_adv")]
    #[doc(alias = "oggpack_adv1")]
    #[doc(alias = "oggpackB_adv1")]
    pub const fn skip_bits(&mut self, bits: u64) {
        let end = bits.saturating_add(self.endbit as u64);
        if end.div_ceil(8) > (self.buffer.len() - self.endbyte) as u64 {
            self.overflow();
            return;
        }
        self.endbyte += (end / 8) as usize;
        self.endbit = (end % 8) as u32;
    }

    const fn overflow(&mut self) {
        self.endbyte = self.buffer.len();
        self.endbit = 1;
    }

    /// Returns the number of bytes read or skipped so far, including an incomplete last one.
    ///
    /// After a read past the end, it is one more than the buffer has.
    // Upstream C: libogg/src/bitwise.c:oggpack_bytes
    #[doc(alias = "oggpack_bytes")]
    #[doc(alias = "oggpackB_bytes")]
    #[must_use]
    pub const fn consumed_bytes(&self) -> usize {
        self.endbyte + self.endbit.div_ceil(8) as usize
    }

    /// Returns the number of bits read or skipped so far.
    ///
    /// After a read past the end, it is one more than the buffer has.
    // Upstream C: libogg/src/bitwise.c:oggpack_bits
    #[doc(alias = "oggpack_bits")]
    #[doc(alias = "oggpackB_bits")]
    #[must_use]
    pub const fn consumed_bits(&self) -> u64 {
        self.endbyte as u64 * 8 + self.endbit as u64
    }
}
