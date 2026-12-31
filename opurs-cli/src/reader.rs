//! Reads the streams of an Ogg Opus file, RFC 7845.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    mem,
};

use moggy::{Hole, Page, PageSeek, PageSync, StreamDecoder};

use crate::{
    error::Error,
    headers::{Head, Tags},
};

/// The limits that RFC 7845 gives in sections 5.2 and 6, the second one for each coded stream.
pub(crate) const MAX_TAGS_LEN: usize = 125_829_120;
const MAX_PACKET_LEN: usize = 61_440;

/// More than the length of everything that is kept for a stream, except its packets.
const STREAM_LEN: usize = 4096;

/// The limit for everything that is kept for the streams of a link. A single stream never needs more.
///
/// The process can need 1/16 more for the segments of unfinished packets, and `MAX_TAGS_LEN` more
/// while it copies a comment header.
const MAX_LINK_LEN: usize = STREAM_LEN + MAX_TAGS_LEN + 255 * MAX_PACKET_LEN;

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
    input: R,
    sync: PageSync,
    streams: Streams,
    total_bytes: u64,
    skipped_bytes: u64,
}

impl<R: Read> Reader<R> {
    pub(crate) fn new(input: R) -> Self {
        Self {
            input,
            sync: PageSync::new(),
            streams: Streams::default(),
            total_bytes: 0,
            skipped_bytes: 0,
        }
    }

    /// Returns the number of bytes read so far.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Returns the number of bytes that belong to no intact page.
    pub(crate) fn skipped_bytes(&self) -> u64 {
        self.skipped_bytes
    }

    /// Returns the serial number of the first Opus stream in this link.
    pub(crate) fn main_serial(&self) -> Option<u32> {
        self.streams.main
    }

    /// Returns the number of streams for each other codec.
    pub(crate) fn other_codecs(&self) -> &BTreeMap<&'static str, u64> {
        &self.streams.other_codecs
    }

    pub(crate) fn problems(&self) -> &Problems {
        &self.streams.problems
    }

    /// Returns the next event, or `None` at the end of the input.
    ///
    /// # Errors
    ///
    /// If the input cannot be read, or if a header of the first Opus stream in a link is missing or
    /// invalid.
    // Upstream C: opusfile/src/opusfile.c:op_get_next_page
    pub(crate) fn next_event(&mut self) -> Result<Option<Event>, Error> {
        loop {
            let skipped = match self.sync.seek_page() {
                PageSeek::Page(page) if page.version() == 0 => {
                    let event = self.streams.read(&page)?;
                    debug_assert!(self.streams.len <= MAX_LINK_LEN);
                    if let Some(event) = event {
                        return Ok(Some(event));
                    }
                    0
                }
                // A stream refuses pages of other versions.
                PageSeek::Page(page) => page.header().len() + page.body().len(),
                PageSeek::Skipped(bytes) => bytes,
                PageSeek::NeedMoreData => {
                    let bytes = self.sync.read_from(&mut self.input)?;
                    self.total_bytes += bytes as u64;
                    if bytes > 0 {
                        continue;
                    }
                    // `opusfile` loses the pages behind a damaged header at the end.
                    match self.sync.skip_incomplete_page() {
                        0 => break,
                        bytes => bytes,
                    }
                }
            };
            self.skipped_bytes += skipped as u64;
        }
        self.streams.end_link()?;
        Ok(None)
    }
}

/// The streams of a link, and what is known about those of earlier links.
#[derive(Debug, Default)]
struct Streams {
    /// The Opus streams of this link.
    opus: BTreeMap<u32, Stream>,
    /// The first Opus stream of this link.
    main: Option<u32>,
    /// The length of everything that is kept for `opus`.
    len: usize,
    /// The number of streams with both headers in this link.
    started: usize,
    /// The last page started a stream. All streams of a link start before their other pages.
    is_at_start: bool,
    /// The serial number of the last page.
    last_serial: Option<u32>,
    /// The serial numbers of the other streams in this link.
    others: BTreeSet<u32>,
    other_codecs: BTreeMap<&'static str, u64>,
    /// The serial numbers of all streams in the file.
    serials: BTreeSet<u32>,
    problems: Problems,
}

impl Streams {
    // Upstream C: opusfile/src/opusfile.c:op_fetch_headers_impl, opusfile/src/opusfile.c:op_fetch_and_process_page
    fn read(&mut self, page: &Page<'_>) -> Result<Option<Event>, Error> {
        let serial = page.serial();
        self.shrink_other_stream(serial);
        // Without an identification header, the flag does not start a stream again.
        let stream = self.opus.get(&serial);
        let is_running = stream.is_some_and(|stream| !stream.has_ended);
        let is_repeated = page.is_first() && is_running && !page.body().starts_with(Head::MAGIC);
        self.problems.repeated_starts += u64::from(is_repeated);
        if page.is_first() && !is_repeated {
            let is_new_link = !self.is_at_start;
            if is_new_link {
                self.end_link()?;
                self.is_at_start = true;
            }
            self.start_stream(page)?;
            return Ok(is_new_link.then_some(Event::Link));
        }
        self.is_at_start = false;
        let Some(stream) = self.opus.get_mut(&serial) else {
            self.problems.lost_pages += u64::from(!self.others.contains(&serial));
            return Ok(None);
        };
        let other_len = self.len - stream.len();
        let audio = stream.read(page, MAX_LINK_LEN - other_len);
        if let Some(number) = stream.number {
            self.len = other_len + stream.len();
            return Ok(Some(Event::Audio(number, audio)));
        }
        let start = stream.start(audio);
        self.len = other_len + stream.len();
        match start {
            Ok(None) => Ok(None),
            Ok(Some(start)) => {
                stream.number = Some(self.started);
                self.started += 1;
                Ok(Some(Event::Start(start)))
            }
            Err(error) => self.refuse(serial, error).map(|()| None),
        }
    }

    /// Gives back the unused memory of the last stream if the next page belongs to another one.
    fn shrink_other_stream(&mut self, serial: u32) {
        let last = self.last_serial.replace(serial);
        let last = last.filter(|&last| last != serial);
        if let Some(stream) = last.and_then(|last| self.opus.get_mut(&last)) {
            // Otherwise thousands of streams keep the memory of a full page, beyond `MAX_LINK_LEN`.
            stream.decoder.shrink_to_fit();
        }
    }

    // Upstream C: opusfile/src/opusfile.c:op_fetch_headers_impl
    fn start_stream(&mut self, page: &Page<'_>) -> Result<(), Error> {
        let serial = page.serial();
        if self.opus.contains_key(&serial) || self.others.contains(&serial) {
            self.problems.repeated_starts += 1;
            return Ok(());
        }
        self.problems.reused_serials += u64::from(!self.serials.insert(serial));
        if !page.body().starts_with(Head::MAGIC) {
            let mut codecs = OTHER_CODECS.iter();
            let codec = codecs.find(|(start, _)| page.body().starts_with(start));
            let codec = codec.map_or("unknown", |&(_, codec)| codec);
            *self.other_codecs.entry(codec).or_default() += 1;
            self.others.insert(serial);
            return Ok(());
        }
        self.main.get_or_insert(serial);
        // No other packet can be on this page.
        let segments = page.segment_table();
        let is_single = segments.iter().position(|&len| len < 255) == segments.len().checked_sub(1);
        let head = if is_single {
            Head::decode(page.body())
        } else {
            Err(Error::Head)
        };
        match head {
            Ok(head) if self.len + STREAM_LEN <= MAX_LINK_LEN => {
                self.opus.insert(serial, Stream::new(page, head));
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
        if let Some(stream) = self.opus.remove(&serial) {
            self.len -= stream.len();
        }
        self.others.insert(serial);
        self.problems.refused_streams += 1;
        Ok(())
    }

    fn end_link(&mut self) -> Result<(), Error> {
        debug_assert_eq!(self.len, self.opus.values().map(Stream::len).sum());
        let streams = self.opus.iter();
        let unfinished = streams.filter(|(_, stream)| stream.number.is_none());
        let unfinished = unfinished.map(|(&serial, _)| serial).collect::<Vec<_>>();
        for serial in unfinished {
            self.refuse(serial, Error::Tags)?;
        }
        self.opus.clear();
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
    decoder: StreamDecoder,
    /// A packet was too long, and is missing before the next page.
    has_lost_packet: bool,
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
    fn new(page: &Page<'_>, head: Head) -> Self {
        let mut stream = Self {
            serial: page.serial(),
            head,
            number: None,
            decoder: StreamDecoder::new(page.serial()),
            has_lost_packet: false,
            tags_len: 0,
            header_bytes: 0,
            has_header_gap: false,
            has_ended: false,
        };
        // The gap in front does not count, because the stream can start with any page number.
        let page = stream.read(page, STREAM_LEN + MAX_TAGS_LEN);
        stream.header_bytes = page.len;
        stream
    }

    /// Returns the length of everything that is kept for this stream.
    fn len(&self) -> usize {
        STREAM_LEN + self.tags_len + self.decoder.buffered_len()
    }

    /// Reads the packets on `page`. The stream can have `max_len` bytes at the end.
    // Upstream C: opusfile/src/opusfile.c:op_collect_audio_packets
    fn read(&mut self, page: &Page<'_>, max_len: usize) -> AudioPage {
        let max_packet_len = if self.number.is_some() {
            MAX_PACKET_LEN * usize::from(self.head.streams)
        } else {
            MAX_TAGS_LEN
        };
        let max_len = max_packet_len.min(max_len - STREAM_LEN - self.tags_len);
        self.has_ended = page.is_last();
        let mut has_gap = mem::take(&mut self.has_lost_packet);
        has_gap |= self.decoder.push_page(page).is_err();
        let mut packets = Vec::new();
        loop {
            match self.decoder.next_packet() {
                Ok(Some(packet)) if packet.data.len() <= max_len => {
                    packets.push(packet.data.to_vec());
                }
                Ok(Some(_)) | Err(Hole) => has_gap = true,
                Ok(None) => break,
            }
        }
        if self.decoder.buffered_len() > max_len {
            self.decoder.reset();
            self.has_lost_packet = true;
        }
        AudioPage {
            packets,
            granule: page.granule_position().map(i64::cast_unsigned),
            is_last: page.is_last(),
            has_gap,
            has_packet_end: page.completed_packets() > 0,
            len: (page.header().len() + page.body().len()) as u64,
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
        if !page.packets.is_empty() || self.decoder.buffered_len() > 0 {
            return Err(Error::Tags);
        }
        self.tags_len = packet.len();
        // Otherwise a single stream keeps the memory of its comment header twice to the end.
        self.decoder.shrink_to_fit();
        Ok(Some(Start {
            serial: self.serial,
            head: self.head.clone(),
            tags: Tags::decode(packet)?,
            page_bytes: self.header_bytes,
            has_gap: self.has_header_gap,
        }))
    }
}
