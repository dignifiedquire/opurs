//! Assembles packets from the pages of a logical bitstream.

use alloc::vec::Vec;

use crate::{
    Hole, OutOfMemory, Packet, Page, PushPageError,
    packet::granule_position,
    segment::{FIRST, HOLE, LAST, Segment},
};

/// Tracks the current decode state of the current logical bitstream.
// Upstream C: libogg/include/ogg/ogg.h:ogg_stream_state
#[derive(Clone, derive_more::Debug)]
#[doc(alias = "ogg_stream_state")]
pub struct StreamDecoder {
    /// Bytes from packet bodies.
    #[debug("{} bytes", body_data.len())]
    body_data: Vec<u8>,
    body_returned: usize,
    #[debug("{} segments", segments.len())]
    segments: Vec<Segment>,
    /// The segments up to the end of the last complete packet.
    segments_complete: usize,
    segments_returned: usize,
    has_last_packet: bool,
    serial: u32,
    /// The number of the page in sequence, or -1 if any page can follow. It does not wrap.
    next_page_number: i64,
    packet_number: u64,
}

/// The extent of a packet in the segments and the data.
#[derive(Clone, Copy, Debug)]
struct Span {
    segments: usize,
    bytes: usize,
    is_first: bool,
    is_last: bool,
    granule_position: i64,
}

impl StreamDecoder {
    /// Creates the state of a stream and assigns it a given serial number.
    ///
    /// The first page has to be the one with the number 0. Otherwise the packets
    /// start with a [`Hole`]. To start in the middle of a stream, call
    /// [`reset`](Self::reset) first.
    // Upstream C: libogg/src/framing.c:ogg_stream_init
    #[doc(alias = "ogg_stream_init")]
    #[must_use]
    pub const fn new(serial: u32) -> Self {
        Self {
            body_data: Vec::new(),
            body_returned: 0,
            segments: Vec::new(),
            segments_complete: 0,
            segments_returned: 0,
            has_last_packet: false,
            serial,
            next_page_number: 0,
            packet_number: 0,
        }
    }

    /// Drops the buffered data and sets the values back to initial values.
    ///
    /// The stream can go on with any page. It is a good idea to call this before
    /// seeking within a bitstream.
    // Upstream C: libogg/src/framing.c:ogg_stream_reset
    #[doc(alias = "ogg_stream_reset")]
    pub fn reset(&mut self) {
        self.body_data.clear();
        self.body_returned = 0;
        self.segments.clear();
        self.segments_complete = 0;
        self.segments_returned = 0;
        self.has_last_packet = false;
        self.next_page_number = -1;
        self.packet_number = 0;
    }

    /// Reinitializes the values and sets the stream serial number to the given value.
    ///
    /// The rest is as for [`reset`](Self::reset).
    // Upstream C: libogg/src/framing.c:ogg_stream_reset_serialno
    #[doc(alias = "ogg_stream_reset_serialno")]
    pub fn reset_with_serial(&mut self, serial: u32) {
        self.reset();
        self.serial = serial;
    }

    /// Returns whether we have buffered the last packet in the logical bitstream.
    ///
    /// This stays true until a reset, also after
    /// [`next_packet`](Self::next_packet) has returned the packet. So take out
    /// packets until there are no more, whatever this returns.
    // Upstream C: libogg/src/framing.c:ogg_stream_eos
    #[doc(alias = "ogg_stream_eos")]
    #[must_use]
    pub const fn has_last_packet(&self) -> bool {
        self.has_last_packet
    }

    /// Sets the number of the page in sequence. A page with another number is a gap in the data.
    ///
    /// The page after number 4294967295 has the number 0, and counts as a gap
    /// unless this sets the number to 0 before.
    ///
    /// libogg does not have this function.
    pub fn set_next_page_number(&mut self, page_number: u32) {
        self.next_page_number = i64::from(page_number);
    }

    /// Returns the number of bytes from packets that were not returned yet.
    ///
    /// A packet can be of arbitrary size and stays in memory until its last page
    /// arrives. To limit the memory, call [`reset`](Self::reset) once this number
    /// is too high.
    ///
    /// libogg does not have this function.
    #[must_use]
    pub const fn buffered_len(&self) -> usize {
        self.body_data.len() - self.body_returned
    }

    /// Gives back the memory that the buffered data does not need.
    ///
    /// Packets that were not returned yet stay, and so does the start of an unfinished
    /// packet. This limits the memory of a program that reads many streams at the same
    /// time.
    ///
    /// libogg does not have this function.
    pub fn shrink_to_fit(&mut self) {
        self.drop_returned_data();
        self.body_data.shrink_to_fit();
        self.segments.shrink_to_fit();
    }

    /// Cleans up 'returned data'.
    // Upstream C: libogg/src/framing.c:ogg_stream_pagein
    fn drop_returned_data(&mut self) {
        self.body_data.drain(..self.body_returned);
        self.body_returned = 0;
        self.segments.drain(..self.segments_returned);
        self.segments_complete -= self.segments_returned;
        self.segments_returned = 0;
    }

    /// Adds a complete page to the bitstream.
    ///
    /// This breaks the page into packet segments in preparation for outputting a
    /// valid packet to the codec decoding layer.
    ///
    /// # Errors
    ///
    /// Returns a [`PushPageError`] if the page does not belong to the bitstream or
    /// the memory runs out. The buffered data stays.
    // Upstream C: libogg/src/framing.c:ogg_stream_pagein
    #[doc(alias = "ogg_stream_pagein")]
    pub fn push_page(&mut self, page: &Page<'_>) -> Result<(), PushPageError> {
        self.drop_returned_data();

        // Check the serial number.
        if page.serial() != self.serial {
            return Err(PushPageError::WrongSerial);
        }
        if page.version() > 0 {
            return Err(PushPageError::UnsupportedVersion);
        }
        let mut segments = page.segment_table();
        let mut body = page.body();
        self.segments
            .try_reserve(segments.len() + 1)
            .map_err(|_| OutOfMemory)?;
        self.body_data
            .try_reserve(body.len())
            .map_err(|_| OutOfMemory)?;

        // Are we in sequence?
        if i64::from(page.page_number()) != self.next_page_number {
            // Unroll previous partial packet (if any).
            let partial = self.segments.drain(self.segments_complete..);
            let bytes = partial.map(Segment::len).sum::<usize>();
            self.body_data.truncate(self.body_data.len() - bytes);

            // Make a note of dropped data in segment table.
            if self.next_page_number != -1 {
                self.segments.push(Segment {
                    lacing: HOLE,
                    granule_position: -1,
                });
                self.segments_complete += 1;
            }
        }

        // Are we a 'continued packet' page? If so, we may need to skip some segments.
        let mut is_first = page.is_first();
        let has_partial = self.segments.last().is_some_and(|last| !last.ends_packet());
        if page.is_continued() && !has_partial {
            is_first = false;
            while let Some((&len, rest)) = segments.split_first() {
                segments = rest;
                body = body.get(usize::from(len)..).unwrap_or_default();
                if len < 255 {
                    break;
                }
            }
        }
        self.body_data.extend_from_slice(body);

        let start = self.segments.len();
        self.segments.extend(segments.iter().map(|&len| Segment {
            lacing: len.into(),
            granule_position: -1,
        }));
        let added = self.segments.get_mut(start..).unwrap_or_default();
        if is_first && let Some(segment) = added.first_mut() {
            segment.lacing |= FIRST;
        }
        // Set the granulepos on the last granuleval of last full packet.
        if let Some(last) = added.iter().rposition(|segment| segment.ends_packet()) {
            if let Some(segment) = added.get_mut(last) {
                segment.granule_position = page.raw_granule_position();
            }
            self.segments_complete = start + last + 1;
        }
        if page.is_last() {
            self.has_last_packet = true;
            if let Some(segment) = self.segments.last_mut() {
                segment.lacing |= LAST;
            }
        }
        self.next_page_number = i64::from(page.page_number()) + 1;
        Ok(())
    }

    /// Assembles a data packet for output to the codec decoding engine.
    ///
    /// Each successive call returns the next complete packet built from the
    /// segments of the pages. If this returns `None`, more data is needed and
    /// another page should be submitted.
    ///
    /// # Errors
    ///
    /// Returns [`Hole`] if we are out of sync and there is a gap in the data. This
    /// is usually a recoverable error and subsequent calls are likely to succeed.
    // Upstream C: libogg/src/framing.c:ogg_stream_packetout
    #[doc(alias = "ogg_stream_packetout")]
    pub fn next_packet(&mut self) -> Result<Option<Packet<'_>>, Hole> {
        let Some(span) = self.next_span()? else {
            return Ok(None);
        };
        let start = self.body_returned;
        let packet_number = self.packet_number;
        self.body_returned += span.bytes;
        self.segments_returned += span.segments;
        self.packet_number += 1;
        Ok(Some(self.packet(&span, start, packet_number)))
    }

    /// Assembles a data packet and returns it without advancing decoding.
    ///
    /// This would be called speculatively after [`push_page`](Self::push_page) to
    /// check the packet contents before handing it off to a codec for
    /// decompression, or as a simple "is there a packet?" check. To advance
    /// decoding, call [`next_packet`](Self::next_packet).
    ///
    /// # Errors
    ///
    /// Returns [`Hole`] if there is a gap in the data. In this case, decoding does
    /// advance past the gap.
    // Upstream C: libogg/src/framing.c:ogg_stream_packetpeek
    #[doc(alias = "ogg_stream_packetpeek")]
    pub fn peek_packet(&mut self) -> Result<Option<Packet<'_>>, Hole> {
        let span = self.next_span()?;
        Ok(span.map(|span| self.packet(&span, self.body_returned, self.packet_number)))
    }

    /// Gathers the segments of the next packet, or advances past a gap.
    // Upstream C: libogg/src/framing.c:_packetout
    fn next_span(&mut self) -> Result<Option<Span>, Hole> {
        let complete = self
            .segments
            .get(self.segments_returned..self.segments_complete);
        let segments = complete.unwrap_or_default();
        let Some(first) = segments.first() else {
            return Ok(None);
        };
        if first.has(HOLE) {
            // We need to tell the codec there's a gap. It might need to handle previous packet
            // dependencies.
            self.segments_returned += 1;
            self.packet_number += 1;
            return Err(Hole);
        }
        let mut span = Span {
            segments: 0,
            bytes: 0,
            is_first: first.has(FIRST),
            is_last: false,
            granule_position: -1,
        };
        for segment in segments {
            span.segments += 1;
            span.bytes += segment.len();
            span.is_last |= segment.has(LAST);
            span.granule_position = segment.granule_position;
            if segment.ends_packet() {
                break;
            }
        }
        Ok(Some(span))
    }

    fn packet(&self, span: &Span, start: usize, packet_number: u64) -> Packet<'_> {
        let data = self.body_data.get(start..start + span.bytes);
        Packet {
            data: data.unwrap_or_default(),
            is_first: span.is_first,
            is_last: span.is_last,
            granule_position: granule_position(span.granule_position),
            packet_number,
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    const SERIAL: u32 = 7;

    fn push(stream: &mut StreamDecoder, page_number: u8, segment_table: &[u8]) {
        let mut header = [&b"OggS"[..], &[0; 22]].concat();
        header[14..18].copy_from_slice(&SERIAL.to_le_bytes());
        header[18] = page_number;
        header.push(segment_table.len().try_into().unwrap());
        header.extend(segment_table);
        let len = segment_table.iter().copied().map(usize::from).sum();
        let body = vec![page_number; len];
        stream
            .push_page(&Page::new(&header, &body).unwrap())
            .unwrap();
    }

    fn capacity(stream: &StreamDecoder) -> [usize; 2] {
        [stream.body_data.capacity(), stream.segments.capacity()]
    }

    #[test]
    fn a_stream_without_data_needs_no_memory() {
        let mut stream = StreamDecoder::new(SERIAL);
        push(&mut stream, 0, &[200; 255]);
        while stream.next_packet().unwrap().is_some() {}
        assert!(capacity(&stream)[0] >= 200 * 255);
        stream.shrink_to_fit();
        assert_eq!(capacity(&stream), [0, 0]);
    }

    #[test]
    fn packets_that_were_not_returned_stay() {
        let mut stream = StreamDecoder::new(SERIAL);
        push(&mut stream, 0, &[200, 10, 255]);
        assert_eq!(stream.next_packet().unwrap().unwrap().data.len(), 200);
        stream.shrink_to_fit();
        assert_eq!(stream.buffered_len(), 10 + 255);
        let [body_data, segments] = capacity(&stream);
        assert!(body_data < 200 + 10 + 255 && segments < 255);
        assert_eq!(stream.next_packet().unwrap().unwrap().data, [0; 10]);
        push(&mut stream, 1, &[5]);
        let packet = stream.next_packet().unwrap().unwrap();
        assert_eq!(packet.data, [&[0; 255][..], &[1; 5]].concat());
        assert_eq!(packet.packet_number, 2);
    }
}
