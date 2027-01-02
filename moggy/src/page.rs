//! Pages of an Ogg bitstream.

use crc::{Algorithm, Crc, Table};

use crate::{InvalidPage, packet::granule_position};

pub(crate) const FIXED_LEN: usize = 27;
pub(crate) const MAX_HEADER_LEN: usize = FIXED_LEN + 255;

pub(crate) const CONTINUED: u8 = 0x01;
pub(crate) const FIRST: u8 = 0x02;
pub(crate) const LAST: u8 = 0x04;

// The same as the ethernet generator polynomial, although we use an unreflected alg and an
// init/final of 0, not 0xffffffff.
const OGG_CRC: Algorithm<u32> = Algorithm {
    width: 32,
    poly: 0x04c1_1db7,
    init: 0,
    refin: false,
    refout: false,
    xorout: 0,
    check: 0x89a1_897f,
    residue: 0,
};
// `Table<1>`, the default of the crate, is 7 to 13 times slower.
// Upstream C: libogg/src/framing.c:_ogg_crc_init
static CRC: Crc<u32, Table<16>> = Crc::<u32, Table<16>>::new(&OGG_CRC);

/// The data for an Ogg page.
///
/// Ogg pages are the fundamental unit of framing and interleave in an Ogg
/// bitstream. They are made up of packet segments of up to 255 bytes each. There
/// can be as many as 255 packet segments per page, for a maximum page size of a
/// little under 64 kB. This is not a practical limitation as the segments can be
/// joined across page boundaries allowing packets of arbitrary size. In practice
/// many applications will not completely fill all pages because they flush the
/// accumulated packets periodically in order to bound latency more tightly.
// Upstream C: libogg/include/ogg/ogg.h:ogg_page
#[derive(Clone, Copy, derive_more::Debug, PartialEq, Eq)]
#[doc(alias = "ogg_page")]
pub struct Page<'a> {
    #[debug(skip)]
    fixed: &'a [u8; FIXED_LEN],
    #[debug("{} bytes", header.len())]
    header: &'a [u8],
    #[debug("{} bytes", body.len())]
    body: &'a [u8],
}

impl<'a> Page<'a> {
    /// Combines a header with its body.
    ///
    /// This compares only the lengths. [`PageSync`](crate::PageSync) also checks
    /// the capture pattern and the checksum.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidPage`] if a length differs from the segment table.
    pub fn new(header: &'a [u8], body: &'a [u8]) -> Result<Self, InvalidPage> {
        let (fixed, segments) = header.split_first_chunk().ok_or(InvalidPage)?;
        if segments.len() != usize::from(fixed[26]) || body.len() != body_len(segments) {
            return Err(InvalidPage);
        }
        Ok(Self {
            fixed,
            header,
            body,
        })
    }

    /// Returns the page header, including the segment table.
    #[must_use]
    pub const fn header(&self) -> &'a [u8] {
        self.header
    }

    /// Returns the data for this page.
    #[must_use]
    pub const fn body(&self) -> &'a [u8] {
        self.body
    }

    /// Returns the lengths of the packet segments. A packet ends with a segment of less than 255
    /// bytes.
    #[must_use]
    pub fn segment_table(&self) -> &'a [u8] {
        self.header.get(FIXED_LEN..).unwrap_or_default()
    }

    /// Returns the version of the page. In the current version of Ogg, it is always 0.
    // Upstream C: libogg/src/framing.c:ogg_page_version
    #[doc(alias = "ogg_page_version")]
    #[must_use]
    pub const fn version(&self) -> u8 {
        self.fixed[4]
    }

    /// Returns whether this page contains packet data which has been continued from the previous
    /// page.
    // Upstream C: libogg/src/framing.c:ogg_page_continued
    #[doc(alias = "ogg_page_continued")]
    #[must_use]
    pub const fn is_continued(&self) -> bool {
        self.fixed[5] & CONTINUED != 0
    }

    /// Returns whether this page is at the beginning of the logical bitstream.
    // Upstream C: libogg/src/framing.c:ogg_page_bos
    #[doc(alias = "ogg_page_bos")]
    #[must_use]
    pub const fn is_first(&self) -> bool {
        self.fixed[5] & FIRST != 0
    }

    /// Returns whether this page is at the end of the logical bitstream.
    // Upstream C: libogg/src/framing.c:ogg_page_eos
    #[doc(alias = "ogg_page_eos")]
    #[must_use]
    pub const fn is_last(&self) -> bool {
        self.fixed[5] & LAST != 0
    }

    /// Returns the exact granular position of the packet data contained at the end of this page.
    ///
    /// This is useful for tracking location when seeking or decoding. For
    /// example, in audio codecs this position is the pcm sample number and in
    /// video this is the frame number.
    ///
    /// It is `None` if the field is -1, which stands for a page on which no
    /// packet ends.
    // Upstream C: libogg/src/framing.c:ogg_page_granulepos
    #[doc(alias = "ogg_page_granulepos")]
    #[must_use]
    pub fn granule_position(&self) -> Option<i64> {
        granule_position(self.raw_granule_position())
    }

    #[must_use]
    pub(crate) const fn raw_granule_position(&self) -> i64 {
        let f = self.fixed;
        i64::from_le_bytes([f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13]])
    }

    /// Returns the unique serial number for the logical bitstream of this page.
    // Upstream C: libogg/src/framing.c:ogg_page_serialno
    #[doc(alias = "ogg_page_serialno")]
    #[must_use]
    pub const fn serial(&self) -> u32 {
        let f = self.fixed;
        u32::from_le_bytes([f[14], f[15], f[16], f[17]])
    }

    /// Returns the sequential page number.
    ///
    /// This is useful for ordering pages or determining when pages have been
    /// lost.
    // Upstream C: libogg/src/framing.c:ogg_page_pageno
    #[doc(alias = "ogg_page_pageno")]
    #[must_use]
    pub const fn page_number(&self) -> u32 {
        let f = self.fixed;
        u32::from_le_bytes([f[18], f[19], f[20], f[21]])
    }

    /// Returns the number of packets that are completed on this page.
    ///
    /// If the leading packet is begun on a previous page, but ends on this page,
    /// it's counted.
    ///
    /// If a page consists of a packet begun on a previous page, and a new packet
    /// begun (but not completed) on this page, this returns 1. If a page happens to
    /// be a single packet that was begun on a previous page, and spans to the next
    /// page (in the case of a three or more page packet), this returns 0. In both
    /// cases, [`is_continued`](Self::is_continued) returns `true`.
    // Upstream C: libogg/src/framing.c:ogg_page_packets
    #[doc(alias = "ogg_page_packets")]
    #[must_use]
    pub fn completed_packets(&self) -> usize {
        self.segment_table()
            .iter()
            .filter(|&&len| len < 255)
            .count()
    }

    /// Computes the checksum of a page and stores it in the header.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidPage`] if the header is too short for a checksum.
    // Upstream C: libogg/src/framing.c:ogg_page_checksum_set
    #[doc(alias = "ogg_page_checksum_set")]
    pub fn set_checksum(header: &mut [u8], body: &[u8]) -> Result<(), InvalidPage> {
        header.get_mut(22..26).ok_or(InvalidPage)?.fill(0);
        let crc = checksum(&[header, body]);
        if let Some(field) = header.get_mut(22..26) {
            field.copy_from_slice(&crc.to_le_bytes());
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn has_valid_checksum(&self) -> bool {
        let mut fixed = *self.fixed;
        fixed[22..26].fill(0);
        let crc = checksum(&[&fixed, self.segment_table(), self.body]);
        self.fixed[22..26] == crc.to_le_bytes()
    }
}

/// Returns the checksum of all parts as if they were one buffer.
// Upstream C: libogg/src/framing.c:_os_update_crc
#[must_use]
fn checksum(parts: &[&[u8]]) -> u32 {
    let mut digest = CRC.digest();
    for part in parts {
        digest.update(part);
    }
    digest.finalize()
}

/// Counts up the body length in the segment table.
#[must_use]
pub(crate) fn body_len(segments: &[u8]) -> usize {
    segments.iter().copied().map(usize::from).sum()
}
