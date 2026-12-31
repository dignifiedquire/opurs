//! Writes the pages of an Ogg stream.

use std::io::{self, Write};

use moggy::{EndOfStream, StreamEncoder};

/// The most segments on a page.
const MAX_SEGMENTS: usize = 255;

/// The longest body of a page.
const MAX_BODY_LEN: usize = MAX_SEGMENTS * 255;

/// Collects packets and writes them as pages.
#[derive(Debug)]
pub(crate) struct PageWriter<W> {
    output: W,
    stream: StreamEncoder,
    /// The samples that a page can have at most, or 0 for no limit.
    max_delay: u64,
    /// The number of segments that are on no page yet.
    segments: usize,
    /// The end of the last packet, and the end of the last page.
    position: u64,
    page_position: u64,
}

impl<W: Write> PageWriter<W> {
    pub(crate) fn new(output: W, serial: u32, max_delay: u64) -> Self {
        Self {
            output,
            stream: StreamEncoder::new(serial),
            max_delay,
            segments: 0,
            position: 0,
            page_position: 0,
        }
    }

    /// Writes a packet that has a page of its own.
    pub(crate) fn write_header(&mut self, packet: &[u8]) -> io::Result<()> {
        self.add(packet, 0, EndOfStream::No)?;
        self.write_pages()
    }

    /// Adds a packet that ends at `position`, and writes a page if it has enough audio.
    // Upstream C: libopusenc/src/ogg_packer.c:oggp_commit_packet
    pub(crate) fn write_packet(&mut self, packet: &[u8], position: u64) -> io::Result<()> {
        self.add(packet, position, EndOfStream::No)?;
        if self.max_delay > 0 && position - self.page_position >= self.max_delay {
            self.write_pages()?;
        }
        Ok(())
    }

    /// Writes the last packet and the end of the stream.
    pub(crate) fn write_last_packet(&mut self, packet: &[u8], position: u64) -> io::Result<()> {
        self.add(packet, position, EndOfStream::Yes)?;
        self.write_pages()?;
        self.output.flush()
    }

    // Upstream C: libopusenc/src/ogg_packer.c:oggp_commit_packet
    fn add(&mut self, packet: &[u8], position: u64, end: EndOfStream) -> io::Result<()> {
        let segments = packet.len() / 255 + 1;
        let is_late = self.max_delay > 0 && position - self.page_position > self.max_delay;
        if self.segments + segments > MAX_SEGMENTS || is_late {
            self.write_pages()?;
        }
        let granule_position = Some(position.cast_signed());
        self.stream.push_packet(packet, granule_position, end)?;
        self.segments += segments;
        self.position = position;
        Ok(())
    }

    /// Writes all packets. Only a packet that is too long for a page needs more than one.
    // Upstream C: libopusenc/src/ogg_packer.c:oggp_flush_page
    fn write_pages(&mut self) -> io::Result<()> {
        while let Some(page) = self.stream.flush_page_with_fill(MAX_BODY_LEN) {
            page.write_to(&mut self.output)?;
        }
        self.segments = 0;
        self.page_position = self.position;
        Ok(())
    }
}
