//! Reads the streams of an Ogg Opus file, RFC 7845.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
};

use crate::{
    error::Error,
    headers::{Head, Tags},
    ogg::{Page, PageReader},
};

/// The limits that RFC 7845 gives in sections 5.2 and 6, the second one for each coded stream.
const MAX_TAGS_LEN: usize = 125_829_120;
const MAX_PACKET_LEN: usize = 61_440;

/// More than the length of everything that is kept for a stream, except its packets.
const STREAM_LEN: usize = 4096;

/// The limit for everything that is kept for the streams of a link. A single stream never needs more.
const MAX_LINK_LEN: usize = STREAM_LEN + MAX_TAGS_LEN + 255 * MAX_PACKET_LEN;

/// The length of a page without its lacing values and data.
const PAGE_HEADER_LEN: usize = 27;

/// The start of other streams that Ogg files often have.
const OTHER_CODECS: [(&[u8], &str); 5] = [
    (b"\x01vorbis", "Vorbis"),
    (b"\x7fFLAC", "FLAC"),
    (b"\x80theora", "Theora"),
    (b"Speex   ", "Speex"),
    (b"fishead\0", "Skeleton"),
];

/// The start of an Opus stream.
#[derive(Debug)]
pub(crate) struct Start {
    pub(crate) serial: u32,
    pub(crate) head: Head,
    pub(crate) tags: Tags,
    /// The length of the pages up to here.
    pub(crate) page_bytes: u64,
    /// A page between the headers is missing.
    pub(crate) has_gap: bool,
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
    /// A packet ends here, even if its start is missing.
    pub(crate) has_packet_end: bool,
    /// The length with the header.
    pub(crate) len: u64,
}

#[derive(Debug)]
pub(crate) enum Event {
    /// All streams so far are over. A chained file has several links in a row, each with one or more
    /// streams at the same time.
    Link,
    Start(Start),
    /// A page of the stream with this number. The first [`Event::Start`] of a link has the number 0.
    Audio(usize, AudioPage),
}

/// The problems that belong to no single stream.
#[derive(Debug, Default)]
pub(crate) struct Problems {
    /// The pages of streams without a start.
    pub(crate) lost_pages: u64,
    /// The Opus streams with invalid headers, next to a valid one.
    pub(crate) refused_streams: u64,
    pub(crate) repeated_starts: u64,
    /// The streams with the serial number of a stream in an earlier link.
    pub(crate) reused_serials: u64,
}

/// Reads all Opus streams.
#[derive(Debug)]
pub(crate) struct Reader<R> {
    pages: PageReader<R>,
    /// The Opus streams of this link.
    streams: BTreeMap<u32, Stream>,
    /// The first Opus stream of this link.
    main: Option<u32>,
    /// The length of everything that is kept for `streams`.
    len: usize,
    /// The number of streams with both headers in this link.
    started: usize,
    /// The last page started a stream. All streams of a link start before their other pages.
    is_at_start: bool,
    /// The serial numbers of the other streams in this link.
    others: BTreeSet<u32>,
    other_codecs: BTreeMap<&'static str, u64>,
    /// The serial numbers of all streams in the file.
    serials: BTreeSet<u32>,
    problems: Problems,
}

impl<R: Read> Reader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            pages: PageReader::new(input),
            streams: BTreeMap::new(),
            main: None,
            len: 0,
            started: 0,
            is_at_start: false,
            others: BTreeSet::new(),
            other_codecs: BTreeMap::new(),
            serials: BTreeSet::new(),
            problems: Problems::default(),
        }
    }

    pub(crate) fn pages(&self) -> &PageReader<R> {
        &self.pages
    }

    /// Returns the serial number of the first Opus stream in this link.
    pub(crate) fn main_serial(&self) -> Option<u32> {
        self.main
    }

    /// Returns the number of streams for each other codec.
    pub(crate) fn other_codecs(&self) -> &BTreeMap<&'static str, u64> {
        &self.other_codecs
    }

    pub(crate) fn problems(&self) -> &Problems {
        &self.problems
    }

    /// Returns the next event, or `None` at the end of the input.
    ///
    /// # Errors
    ///
    /// If the input cannot be read, or if a header of the first Opus stream in a link is missing or
    /// invalid.
    // Upstream C: opusfile/src/opusfile.c:op_fetch_headers_impl, opusfile/src/opusfile.c:op_fetch_and_process_page
    pub(crate) fn next_event(&mut self) -> Result<Option<Event>, Error> {
        while let Some(page) = self.pages.next_page()? {
            // Without an identification header, the flag does not start a stream again.
            let stream = self.streams.get(&page.serial);
            let is_running = stream.is_some_and(|stream| !stream.has_ended);
            let is_repeated = page.is_first && is_running && !page.body.starts_with(Head::MAGIC);
            self.problems.repeated_starts += u64::from(is_repeated);
            if page.is_first && !is_repeated {
                let is_new_link = !self.is_at_start;
                if is_new_link {
                    self.end_link()?;
                    self.is_at_start = true;
                }
                self.start_stream(&page)?;
                if is_new_link {
                    return Ok(Some(Event::Link));
                }
                continue;
            }
            self.is_at_start = false;
            let Some(stream) = self.streams.get_mut(&page.serial) else {
                self.problems.lost_pages += u64::from(!self.others.contains(&page.serial));
                continue;
            };
            let other_len = self.len - stream.len();
            let audio = stream.read(&page, MAX_LINK_LEN - other_len);
            if let Some(number) = stream.number {
                self.len = other_len + stream.len();
                return Ok(Some(Event::Audio(number, audio)));
            }
            let start = stream.start(audio);
            self.len = other_len + stream.len();
            match start {
                Ok(None) => {}
                Ok(Some(start)) => {
                    stream.number = Some(self.started);
                    self.started += 1;
                    return Ok(Some(Event::Start(start)));
                }
                Err(error) => self.refuse(page.serial, error)?,
            }
        }
        self.end_link()?;
        Ok(None)
    }

    // Upstream C: opusfile/src/opusfile.c:op_fetch_headers_impl
    fn start_stream(&mut self, page: &Page) -> Result<(), Error> {
        let serial = page.serial;
        if self.streams.contains_key(&serial) || self.others.contains(&serial) {
            self.problems.repeated_starts += 1;
            return Ok(());
        }
        self.problems.reused_serials += u64::from(!self.serials.insert(serial));
        if !page.body.starts_with(Head::MAGIC) {
            let mut codecs = OTHER_CODECS.iter();
            let codec = codecs.find(|(start, _)| page.body.starts_with(start));
            let codec = codec.map_or("unknown", |&(_, codec)| codec);
            *self.other_codecs.entry(codec).or_default() += 1;
            self.others.insert(serial);
            return Ok(());
        }
        self.main.get_or_insert(serial);
        // No other packet can be on this page.
        let is_single =
            page.lacing.iter().position(|&len| len < 255) == page.lacing.len().checked_sub(1);
        let head = if is_single {
            Head::decode(&page.body)
        } else {
            Err(Error::Head)
        };
        match head {
            Ok(head) if self.len + STREAM_LEN <= MAX_LINK_LEN => {
                self.streams.insert(serial, Stream::new(page, head));
                self.len += STREAM_LEN;
                Ok(())
            }
            Ok(_) => self.refuse(serial, Error::Head),
            Err(error) => self.refuse(serial, error),
        }
    }

    /// Goes on without a broken stream, unless it is the first Opus stream of the link.
    fn refuse(&mut self, serial: u32, error: Error) -> Result<(), Error> {
        if self.main == Some(serial) {
            return Err(error);
        }
        if let Some(stream) = self.streams.remove(&serial) {
            self.len -= stream.len();
        }
        self.others.insert(serial);
        self.problems.refused_streams += 1;
        Ok(())
    }

    fn end_link(&mut self) -> Result<(), Error> {
        let streams = self.streams.iter();
        let unfinished = streams.filter(|(_, stream)| stream.number.is_none());
        let unfinished = unfinished.map(|(&serial, _)| serial).collect::<Vec<_>>();
        for serial in unfinished {
            self.refuse(serial, Error::Tags)?;
        }
        self.streams.clear();
        self.others.clear();
        self.main = None;
        self.len = 0;
        self.started = 0;
        Ok(())
    }
}

#[derive(Debug)]
struct Stream {
    serial: u32,
    head: Head,
    /// The number in [`Event::Audio`], after both headers.
    number: Option<usize>,
    /// The number of the last page.
    sequence: u32,
    /// The start of a packet that goes on in the next page.
    partial: Option<Vec<u8>>,
    /// The length of the comment header, which the user of [`Start`] keeps.
    tags_len: usize,
    /// The length of the pages with headers.
    header_bytes: u64,
    /// A page between the headers is missing.
    has_header_gap: bool,
    /// The last page had the end flag.
    has_ended: bool,
}

impl Stream {
    fn new(page: &Page, head: Head) -> Self {
        Self {
            serial: page.serial,
            head,
            number: None,
            sequence: page.sequence,
            partial: None,
            tags_len: 0,
            header_bytes: page_len(page),
            has_header_gap: false,
            has_ended: page.is_last,
        }
    }

    /// Returns the length of everything that is kept for this stream.
    fn len(&self) -> usize {
        STREAM_LEN + self.tags_len + self.partial.as_ref().map_or(0, Vec::len)
    }

    /// Reads the packets on `page`. The stream can have `max_len` bytes at the end.
    fn read(&mut self, page: &Page, max_len: usize) -> AudioPage {
        let max_packet_len = if self.number.is_some() {
            MAX_PACKET_LEN * usize::from(self.head.streams)
        } else {
            MAX_TAGS_LEN
        };
        let max_len = max_packet_len.min(max_len - STREAM_LEN - self.tags_len);
        let is_next = page.sequence == self.sequence.wrapping_add(1);
        self.sequence = page.sequence;
        self.has_ended = page.is_last;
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
            has_packet_end: page.lacing.iter().any(|&len| len < 255),
            len: page_len(page),
        }
    }

    /// Returns the start of the stream if the comment header ends on `page`.
    fn start(&mut self, mut page: AudioPage) -> Result<Option<Start>, Error> {
        self.header_bytes += page.len;
        self.has_header_gap |= page.has_gap;
        let Some(packet) = page.packets.pop() else {
            return Ok(None);
        };
        // The first audio packet starts on a new page.
        if !page.packets.is_empty() || self.partial.is_some() {
            return Err(Error::Tags);
        }
        self.tags_len = packet.len();
        Ok(Some(Start {
            serial: self.serial,
            head: self.head.clone(),
            tags: Tags::decode(packet)?,
            page_bytes: self.header_bytes,
            has_gap: self.has_header_gap,
        }))
    }
}

fn page_len(page: &Page) -> u64 {
    (PAGE_HEADER_LEN + page.lacing.len() + page.body.len()) as u64
}
