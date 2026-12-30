//! Reads the streams of an Ogg Opus file, RFC 7845.

use std::{collections::BTreeSet, io::Read};

use crate::{
    error::Error,
    headers::{Head, Tags},
    ogg::{Page, PageReader},
};

/// The limits that RFC 7845 gives in sections 5.2 and 6, the second one for each coded stream.
const MAX_TAGS_LEN: usize = 125_829_120;
const MAX_PACKET_LEN: usize = 61_440;

/// The start of an Opus stream. A chained file has several streams in a row.
#[derive(Debug)]
pub(crate) struct Link {
    pub(crate) serial: u32,
    pub(crate) head: Head,
    pub(crate) tags: Tags,
}

/// The packets that end on a single page.
#[derive(Debug)]
pub(crate) struct AudioPage {
    pub(crate) packets: Vec<Vec<u8>>,
    /// The position at the end of the last packet, in samples at 48 kHz.
    pub(crate) granule: Option<u64>,
    /// The stream ends here.
    pub(crate) is_last: bool,
    /// A packet is missing before one of the packets.
    pub(crate) has_gap: bool,
}

#[derive(Debug)]
pub(crate) enum Event {
    Link(Link),
    Audio(AudioPage),
}

/// Reads the first Opus stream of each link.
#[derive(Debug)]
pub(crate) struct Reader<R> {
    pages: PageReader<R>,
    stream: Option<Stream>,
    /// The last page started a stream. All streams of a link start before their other pages.
    is_at_start: bool,
    /// The serial numbers of the other streams in this link.
    others: BTreeSet<u32>,
    other_streams: u64,
    lost_pages: u64,
}

impl<R: Read> Reader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            pages: PageReader::new(input),
            stream: None,
            is_at_start: false,
            others: BTreeSet::new(),
            other_streams: 0,
            lost_pages: 0,
        }
    }

    pub(crate) fn pages(&self) -> &PageReader<R> {
        &self.pages
    }

    /// Returns the number of streams next to the ones that are read.
    pub(crate) fn other_streams(&self) -> u64 {
        self.other_streams
    }

    /// Returns the number of pages from streams without a start.
    pub(crate) fn lost_pages(&self) -> u64 {
        self.lost_pages
    }

    /// Returns the next event, or `None` at the end of the input.
    ///
    /// # Errors
    ///
    /// If the input cannot be read, or if a header is missing or invalid.
    pub(crate) fn next_event(&mut self) -> Result<Option<Event>, Error> {
        while let Some(page) = self.pages.next_page()? {
            if page.is_first {
                self.start_stream(&page)?;
                continue;
            }
            self.is_at_start = false;
            let Some(stream) = self
                .stream
                .as_mut()
                .filter(|stream| stream.serial == page.serial)
            else {
                self.lost_pages += u64::from(!self.others.contains(&page.serial));
                continue;
            };
            let mut audio = stream.read(&page);
            if stream.has_tags {
                return Ok(Some(Event::Audio(audio)));
            }
            let Some(packet) = audio.packets.pop() else {
                continue;
            };
            // The first audio packet starts on a new page.
            if !audio.packets.is_empty() || stream.partial.is_some() {
                return Err(Error::Tags);
            }
            let tags = Tags::decode(packet)?;
            stream.has_tags = true;
            return Ok(Some(Event::Link(Link {
                serial: stream.serial,
                head: stream.head,
                tags,
            })));
        }
        self.end_link()?;
        Ok(None)
    }

    fn start_stream(&mut self, page: &Page) -> Result<(), Error> {
        if !self.is_at_start {
            self.end_link()?;
            self.is_at_start = true;
        }
        if self.stream.is_some() || !page.body.starts_with(Head::MAGIC) {
            self.others.insert(page.serial);
            self.other_streams += 1;
            return Ok(());
        }
        self.stream = Some(Stream {
            serial: page.serial,
            head: Head::decode(&page.body)?,
            has_tags: false,
            sequence: page.sequence,
            partial: None,
        });
        Ok(())
    }

    fn end_link(&mut self) -> Result<(), Error> {
        self.others.clear();
        match self.stream.take() {
            Some(stream) if !stream.has_tags => Err(Error::Tags),
            _ => Ok(()),
        }
    }
}

#[derive(Debug)]
struct Stream {
    serial: u32,
    head: Head,
    has_tags: bool,
    /// The number of the last page.
    sequence: u32,
    /// The start of a packet that goes on in the next page.
    partial: Option<Vec<u8>>,
}

impl Stream {
    fn read(&mut self, page: &Page) -> AudioPage {
        let max_len = if self.has_tags {
            MAX_PACKET_LEN * usize::from(self.head.streams)
        } else {
            MAX_TAGS_LEN
        };
        let is_next = page.sequence == self.sequence.wrapping_add(1);
        self.sequence = page.sequence;
        let partial = self.partial.take().filter(|_| is_next);
        let mut has_gap = !is_next || page.is_continued != partial.is_some();
        // `None` if the start of the packet is missing, or if it is too long.
        let mut packet = if page.is_continued {
            partial
        } else {
            Some(Vec::new())
        };
        let mut is_open = page.is_continued;
        let mut packets = Vec::new();
        let mut body = &page.body[..];
        for &len in &page.lacing {
            let part = body.split_off(..usize::from(len)).unwrap_or_default();
            packet = packet.filter(|packet| packet.len() + part.len() <= max_len);
            if let Some(packet) = &mut packet {
                packet.extend_from_slice(part);
            }
            is_open = len == 255;
            if !is_open {
                has_gap |= packet.is_none();
                packets.extend(packet.replace(Vec::new()));
            }
        }
        self.partial = packet.filter(|_| is_open);
        AudioPage {
            packets,
            granule: page.granule,
            is_last: page.is_last,
            has_gap,
        }
    }
}
