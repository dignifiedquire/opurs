//! Builds the pages of a logical bitstream from packets.

use alloc::vec::Vec;

use crate::{
    OutOfMemory, Page,
    page::{self, FIXED_LEN, MAX_HEADER_LEN},
    segment::{FIRST, Segment},
};

const NOMINAL_FILL: usize = 4096;

/// Whether a packet ends its logical bitstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(alias = "e_o_s")]
pub enum EndOfStream {
    /// More packets follow.
    No,
    /// This is the last packet.
    Yes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flush {
    /// Only flushes nominal-size pages.
    Nominal,
    /// Flushes a page regardless of page size, so long as there's any data available at all.
    Force,
}

/// Tracks the current encode state of the current logical bitstream.
///
/// Raw packets are inserted into the stream, and a page is output when enough
/// packets have been written to create a full page.
///
/// # Example
///
/// ```
/// use moggy::{EndOfStream, StreamEncoder};
///
/// let mut file = Vec::new();
/// let mut stream = StreamEncoder::new(1);
/// for (packet, position, end) in [
///     (&b"header"[..], 0, EndOfStream::No),
///     (b"first", 960, EndOfStream::No),
///     (b"second", 1920, EndOfStream::Yes),
/// ] {
///     stream.push_packet(packet, Some(position), end)?;
///     while let Some(page) = stream.next_page() {
///         file.extend_from_slice(page.header());
///         file.extend_from_slice(page.body());
///     }
/// }
/// # assert_eq!(file.len(), 27 + 1 + 6 + 27 + 2 + 5 + 6);
/// # Ok::<(), moggy::OutOfMemory>(())
/// ```
// Upstream C: libogg/include/ogg/ogg.h:ogg_stream_state
#[derive(Clone, derive_more::Debug)]
#[doc(alias = "ogg_stream_state")]
pub struct StreamEncoder {
    /// Bytes from packet bodies.
    #[debug("{} bytes", body_data.len())]
    body_data: Vec<u8>,
    body_returned: usize,
    #[debug("{} segments", segments.len())]
    segments: Vec<Segment>,
    /// Working space for header encode.
    #[debug(skip)]
    header: [u8; MAX_HEADER_LEN],
    has_last_packet: bool,
    /// Set after we've written the initial page of a logical bitstream.
    has_first_page: bool,
    serial: u32,
    page_number: u32,
}

impl StreamEncoder {
    /// Creates the state of a stream and assigns it a given serial number.
    // Upstream C: libogg/src/framing.c:ogg_stream_init
    #[doc(alias = "ogg_stream_init")]
    #[must_use]
    pub const fn new(serial: u32) -> Self {
        Self {
            body_data: Vec::new(),
            body_returned: 0,
            segments: Vec::new(),
            header: [0; MAX_HEADER_LEN],
            has_last_packet: false,
            has_first_page: false,
            serial,
            page_number: 0,
        }
    }

    /// Drops the buffered data and sets the values back to initial values.
    // Upstream C: libogg/src/framing.c:ogg_stream_reset
    #[doc(alias = "ogg_stream_reset")]
    pub fn reset(&mut self) {
        self.body_data.clear();
        self.body_returned = 0;
        self.segments.clear();
        self.has_last_packet = false;
        self.has_first_page = false;
        self.page_number = 0;
    }

    /// Reinitializes the values and sets the stream serial number to the given value.
    // Upstream C: libogg/src/framing.c:ogg_stream_reset_serialno
    #[doc(alias = "ogg_stream_reset_serialno")]
    pub fn reset_with_serial(&mut self, serial: u32) {
        self.reset();
        self.serial = serial;
    }

    /// Returns whether we have buffered the last packet in the logical bitstream.
    ///
    /// This stays true until a reset, also after its page was returned.
    // Upstream C: libogg/src/framing.c:ogg_stream_eos
    #[doc(alias = "ogg_stream_eos")]
    #[must_use]
    pub const fn has_last_packet(&self) -> bool {
        self.has_last_packet
    }

    /// Submits a packet to the bitstream for page encapsulation.
    ///
    /// After this is called, more packets can be submitted, or pages can be
    /// written out.
    ///
    /// A page gets the position of the last packet that ends on it. If that is
    /// `None`, the page gets -1, which tells a reader that no packet ends on it.
    /// The first page always gets the position 0.
    ///
    /// # Errors
    ///
    /// Returns [`OutOfMemory`] if the memory runs out. The buffered data stays.
    // Upstream C: libogg/src/framing.c:ogg_stream_packetin
    #[doc(alias = "ogg_stream_packetin")]
    pub fn push_packet(
        &mut self,
        data: &[u8],
        granule_position: Option<i64>,
        end: EndOfStream,
    ) -> Result<(), OutOfMemory> {
        self.push_packet_parts(&[data], granule_position, end)
    }

    /// Submits the data of one packet in several parts.
    ///
    /// The rest is as for [`push_packet`](Self::push_packet).
    ///
    /// # Errors
    ///
    /// Returns [`OutOfMemory`] if the memory runs out. The buffered data stays.
    // Upstream C: libogg/src/framing.c:ogg_stream_iovecin
    #[doc(alias = "ogg_stream_iovecin")]
    pub fn push_packet_parts(
        &mut self,
        parts: &[&[u8]],
        granule_position: Option<i64>,
        end: EndOfStream,
    ) -> Result<(), OutOfMemory> {
        let mut bytes = 0_usize;
        for part in parts {
            bytes = bytes.checked_add(part.len()).ok_or(OutOfMemory)?;
        }
        let full_segments = bytes / 255;

        // Advance packet data according to `body_returned`. We had to keep it around to return a
        // reference into the buffer last call.
        self.body_data.drain(..self.body_returned);
        self.body_returned = 0;

        self.body_data.try_reserve(bytes).map_err(|_| OutOfMemory)?;
        self.segments
            .try_reserve(full_segments + 1)
            .map_err(|_| OutOfMemory)?;
        for part in parts {
            self.body_data.extend_from_slice(part);
        }

        let start = self.segments.len();
        let granule_position = granule_position.unwrap_or(-1);
        let segment = |lacing| Segment {
            lacing,
            granule_position,
        };
        self.segments.resize(start + full_segments, segment(255));
        self.segments.push(segment((bytes % 255) as u16));
        // Flag the first segment as the beginning of the packet.
        if let Some(segment) = self.segments.get_mut(start) {
            segment.lacing |= FIRST;
        }
        self.has_last_packet |= end == EndOfStream::Yes;
        Ok(())
    }

    /// Forms packets into pages, and returns `None` if insufficient data has accumulated to fill a
    /// page.
    ///
    /// This is typically called in a loop until there are no more pages ready for
    /// output.
    ///
    /// This only returns a page when a "reasonable" amount of packet data is
    /// available. Normally this is appropriate since it limits the overhead of the
    /// Ogg page headers in the bitstream. Call [`flush_page`](Self::flush_page) if
    /// immediate page generation is desired. This may be occasionally necessary,
    /// for example, to limit the temporal latency of a variable bitrate stream.
    ///
    /// The first packet gets a page of its own at once. After the last packet of
    /// the stream, this returns all remaining data.
    ///
    /// The page is removed from the stream.
    // Upstream C: libogg/src/framing.c:ogg_stream_pageout
    #[doc(alias = "ogg_stream_pageout")]
    #[must_use = "the page is removed from the stream"]
    pub fn next_page(&mut self) -> Option<Page<'_>> {
        self.next_page_with_fill(NOMINAL_FILL)
    }

    /// Forms packets into pages, with a specific page spill size.
    ///
    /// This returns a page when at least four packets with more than `fill` bytes
    /// have been accumulated and more data follows, or when a page has 255
    /// segments. [`next_page`](Self::next_page) does the same with 4096 bytes. The
    /// rest is as described there.
    // Upstream C: libogg/src/framing.c:ogg_stream_pageout_fill
    #[doc(alias = "ogg_stream_pageout_fill")]
    #[must_use = "the page is removed from the stream"]
    pub fn next_page_with_fill(&mut self, fill: usize) -> Option<Page<'_>> {
        // The first is the 'were done, now flush' case, the second the 'initial header page' case.
        let flush = if self.has_last_packet || !self.has_first_page {
            Flush::Force
        } else {
            Flush::Nominal
        };
        self.build_page(flush, fill)
    }

    /// Forces remaining packets into a page, regardless of the size of the page.
    ///
    /// This should only be used when you want to flush an undersized page from the
    /// middle of the stream. Otherwise, [`next_page`](Self::next_page) should
    /// always be used.
    ///
    /// Like `next_page`, it should generally be called in a loop, since even a
    /// single packet may span multiple pages. It returns `None` once all packets
    /// have been placed into a page.
    // Upstream C: libogg/src/framing.c:ogg_stream_flush
    #[doc(alias = "ogg_stream_flush")]
    #[must_use = "the page is removed from the stream"]
    pub fn flush_page(&mut self) -> Option<Page<'_>> {
        self.flush_page_with_fill(NOMINAL_FILL)
    }

    /// Forces remaining packets into pages of approximately the requested size.
    ///
    /// This should be used when you want to flush all remaining data from a stream.
    /// [`flush_page`](Self::flush_page) may be used instead if a particular page
    /// size isn't important.
    ///
    /// The rest is as for `flush_page`. A page ends early as described for
    /// [`next_page_with_fill`](Self::next_page_with_fill).
    // Upstream C: libogg/src/framing.c:ogg_stream_flush_fill
    #[doc(alias = "ogg_stream_flush_fill")]
    #[must_use = "the page is removed from the stream"]
    pub fn flush_page_with_fill(&mut self, fill: usize) -> Option<Page<'_>> {
        self.build_page(Flush::Force, fill)
    }

    // Upstream C: libogg/src/framing.c:ogg_stream_flush_i
    fn build_page(&mut self, mut flush: Flush, fill: usize) -> Option<Page<'_>> {
        let is_continued = !self.segments.first()?.has(FIRST);
        let available = self.segments.iter().take(255);

        // Decide how many segments to include.
        let mut count = 0;
        let mut granule_position = -1;
        if self.has_first_page {
            // The extra logic here attempts to do two things:
            // 1) Don't unnecessarily span pages.
            // 2) Unless necessary, don't flush pages if there are less than four packets on them.
            //    This expands page size to reduce unnecessary overhead if incoming packets are
            //    large.
            let mut bytes = 0;
            let mut packets_done = 0;
            let mut packet_just_done = 0;
            for segment in available {
                if bytes > fill && packet_just_done >= 4 {
                    flush = Flush::Force;
                    break;
                }
                bytes += segment.len();
                if segment.ends_packet() {
                    granule_position = segment.granule_position;
                    packets_done += 1;
                    packet_just_done = packets_done;
                } else {
                    packet_just_done = 0;
                }
                count += 1;
            }
            if count == 255 {
                flush = Flush::Force;
            }
        } else {
            // The first page must only include the initial header packet.
            granule_position = 0;
            for segment in available {
                count += 1;
                if segment.ends_packet() {
                    break;
                }
            }
        }
        if flush == Flush::Nominal {
            return None;
        }

        let mut flags = 0;
        if is_continued {
            flags |= page::CONTINUED;
        }
        if !self.has_first_page {
            flags |= page::FIRST;
        }
        if self.has_last_packet && self.segments.len() == count {
            flags |= page::LAST;
        }
        self.has_first_page = true;

        let (fixed, segment_table) = self.header.split_first_chunk_mut::<FIXED_LEN>()?;
        fixed[..4].copy_from_slice(b"OggS");
        fixed[4] = 0;
        fixed[5] = flags;
        fixed[6..14].copy_from_slice(&granule_position.to_le_bytes());
        fixed[14..18].copy_from_slice(&self.serial.to_le_bytes());
        fixed[18..22].copy_from_slice(&self.page_number.to_le_bytes());
        fixed[26] = count as u8;
        self.page_number = self.page_number.wrapping_add(1);

        let start = self.body_returned;
        for (len, segment) in segment_table.iter_mut().zip(self.segments.drain(..count)) {
            *len = segment.len() as u8;
            self.body_returned += segment.len();
        }

        let header = self.header.get_mut(..FIXED_LEN + count)?;
        let body = self.body_data.get(start..self.body_returned)?;
        Page::set_checksum(header, body).ok()?;
        Page::new(header, body).ok()
    }
}
