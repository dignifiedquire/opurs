//! Runs the same calls in moggy and in libogg, and compares every result.

use std::ffi::{c_int, c_long};
#[cfg(feature = "std")]
use std::io::{self, Read};

use moggy::{
    BitOrder, BitReader, BitWriter, BufferFull, EndOfStream, Hole, Lsb, Msb, Packet, Page,
    PageSeek, PageSync, PushPageError, StreamDecoder, StreamEncoder,
};
#[cfg(feature = "std")]
use moggy::{PageReader, ReadPageError};

use crate::libogg::{self, BitFunctions, PacketFacts, PageFacts};

/// The longest page.
const MAX_PAGE_LEN: usize = 27 + 255 + 255 * 255;

/// A call of the sync state or of the stream.
#[derive(Clone, derive_more::Debug)]
pub enum Call {
    PushBytes(#[debug("{} bytes", _0.len())] Vec<u8>),
    /// Reads bytes with `read_from`, or adds them with `push_bytes` in a build without std.
    ReadFrom(#[debug("{} bytes", _0.len())] Vec<u8>),
    SeekPage,
    NextPage,
    /// Uses the search of `ogg_sync_pageseek` in C.
    SkipIncompletePage,
    ResetSync,
    /// Adds a page to the stream without the sync state.
    PushPage {
        #[debug("{header:02x?}")]
        header: Vec<u8>,
        #[debug("{} bytes", body.len())]
        body: Vec<u8>,
    },
    NextPacket,
    PeekPacket,
    Reset,
    ResetWithSerial(u32),
    SetNextPageNumber(u32),
    /// Does nothing in C.
    ShrinkToFit,
}

/// A call of a stream that encodes.
#[derive(Clone, derive_more::Debug)]
pub enum EncodeCall {
    PushPacket {
        #[debug("{} bytes", data.len())]
        data: Vec<u8>,
        granule_position: Option<i64>,
        end: EndOfStream,
    },
    PushPacketParts {
        #[debug("{:?} bytes", parts.iter().map(Vec::len).collect::<Vec<_>>())]
        parts: Vec<Vec<u8>>,
        granule_position: Option<i64>,
        end: EndOfStream,
    },
    NextPage,
    NextPageWithFill(usize),
    FlushPage,
    FlushPageWithFill(usize),
    Reset,
    ResetWithSerial(u32),
}

/// A call of a stream that packs bits.
#[derive(Clone, derive_more::Debug)]
pub enum BitWriteCall {
    /// The bits of `value` above the first `bits` have no effect.
    Write {
        value: u32,
        bits: u32,
    },
    Align,
    Copy {
        #[debug("{} bytes", source.len())]
        source: Vec<u8>,
        /// The number of bits at the end that are not copied, below 8.
        spare_bits: usize,
    },
    /// Cuts at a part of the bytes that were ever written, in 1/65536.
    SetBitLen(u16),
    Clear,
}

/// A call of a reader of bits.
#[derive(Clone, Copy, Debug)]
pub enum BitReadCall {
    Peek(u32),
    /// Calls `oggpack_look1` in C.
    PeekOne,
    Skip(u32),
    /// Calls `oggpack_adv1` in C as long as a bit is left.
    SkipOne,
    Read(u32),
    /// Calls `oggpack_read1` in C.
    ReadOne,
}

/// An order of bits with the functions of libogg for it.
pub trait Order: BitOrder {
    const C: BitFunctions;
}

impl Order for Lsb {
    const C: BitFunctions = libogg::LSB;
}

impl Order for Msb {
    const C: BitFunctions = libogg::MSB;
}

/// How often the results of a run occurred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    pub pages: usize,
    pub skipped: usize,
    pub refused: usize,
    pub packets: usize,
    pub holes: usize,
}

/// A sync state and a stream in both languages.
#[derive(Debug)]
pub struct Lockstep {
    sync: PageSync,
    stream: StreamDecoder,
    c_sync: libogg::Sync,
    c_stream: libogg::Stream,
    coverage: Coverage,
}

impl Lockstep {
    #[must_use]
    pub fn new(serial: u32) -> Self {
        Self {
            sync: PageSync::new(),
            stream: StreamDecoder::new(serial),
            c_sync: libogg::Sync::default(),
            c_stream: libogg::Stream::new(serial),
            coverage: Coverage::default(),
        }
    }

    /// Runs the calls. Each page from the sync state goes to the stream.
    pub fn run<'a>(&mut self, calls: impl IntoIterator<Item = &'a Call>) -> Coverage {
        for call in calls {
            self.call(call);
            assert_eq!(
                c_int::from(self.stream.has_last_packet()),
                self.c_stream.eos(),
                "eos after {call:?}"
            );
            assert_eq!(
                long(self.stream.buffered_len()),
                self.c_stream.buffered_len(),
                "buffered bytes after {call:?}"
            );
        }
        self.coverage
    }

    fn call(&mut self, call: &Call) {
        match call {
            Call::PushBytes(bytes) => {
                let ours = match self.sync.push_bytes(bytes) {
                    Ok(()) => 0,
                    Err(BufferFull) => -1,
                };
                assert_eq!(ours, self.c_sync.push_bytes(bytes), "{call:?}");
            }
            Call::ReadFrom(bytes) => {
                #[cfg(feature = "std")]
                {
                    let mut rest = &bytes[..];
                    while self.sync.read_from(&mut rest).unwrap() > 0 {}
                }
                #[cfg(not(feature = "std"))]
                self.sync.push_bytes(bytes).unwrap();
                assert_eq!(0, self.c_sync.push_bytes(bytes), "{call:?}");
            }
            Call::SeekPage => {
                let page = self.sync.seek_page();
                let ours = match page {
                    PageSeek::Page(page) => {
                        let len = page.header().len() + page.body().len();
                        (long(len), Some(page_facts(&page)))
                    }
                    PageSeek::NeedMoreData => (0, None),
                    PageSeek::Skipped(bytes) => (-long(bytes), None),
                };
                assert_eq!(ours, self.c_sync.pageseek(), "{call:?}");
                self.coverage.skipped += usize::from(ours.0 < 0);
                if let PageSeek::Page(page) = page {
                    let counted = push_page(&mut self.stream, &mut self.c_stream, &page);
                    self.coverage.count_page(counted);
                }
            }
            Call::NextPage => {
                let page = self.sync.next_page();
                let ours = match &page {
                    Ok(Some(page)) => (1, Some(page_facts(page))),
                    Ok(None) => (0, None),
                    Err(Hole) => (-1, None),
                };
                assert_eq!(ours, self.c_sync.pageout(), "{call:?}");
                self.coverage.skipped += usize::from(ours.0 < 0);
                if let Ok(Some(page)) = page {
                    let counted = push_page(&mut self.stream, &mut self.c_stream, &page);
                    self.coverage.count_page(counted);
                }
            }
            Call::SkipIncompletePage => {
                let ours = self.sync.skip_incomplete_page();
                assert_eq!(ours, self.c_sync.skip_incomplete_page(), "{call:?}");
            }
            Call::ResetSync => {
                self.sync.reset();
                assert_eq!(self.c_sync.reset(), 0, "{call:?}");
            }
            Call::PushPage { header, body } => {
                let page = Page::new(header, body).unwrap();
                let counted = push_page(&mut self.stream, &mut self.c_stream, &page);
                self.coverage.count_page(counted);
            }
            Call::NextPacket => {
                let ours = packet_result(self.stream.next_packet());
                assert_eq!(ours, self.c_stream.packetout(), "{call:?}");
                self.coverage.packets += usize::from(ours.0 == 1);
                self.coverage.holes += usize::from(ours.0 < 0);
            }
            Call::PeekPacket => {
                let ours = packet_result(self.stream.peek_packet());
                assert_eq!(ours, self.c_stream.packetpeek(), "{call:?}");
                self.coverage.holes += usize::from(ours.0 < 0);
            }
            Call::Reset => {
                self.stream.reset();
                assert_eq!(self.c_stream.reset(), 0, "{call:?}");
            }
            &Call::ResetWithSerial(serial) => {
                self.stream.reset_with_serial(serial);
                assert_eq!(self.c_stream.reset_serialno(serial), 0, "{call:?}");
            }
            &Call::SetNextPageNumber(page_number) => {
                self.stream.set_next_page_number(page_number);
                self.c_stream.set_pageno(page_number as usize);
            }
            Call::ShrinkToFit => self.stream.shrink_to_fit(),
        }
    }
}

impl Coverage {
    fn count_page(&mut self, result: Result<(), PushPageError>) {
        self.pages += 1;
        self.refused += usize::from(result.is_err());
    }
}

/// Returns the pages that C finds, also behind a damaged header at the end.
///
/// C finds those only if as many bytes follow as the header announces. So many zeros also complete a
/// last page that lost only zeros, and `len` tells whether it counts.
#[must_use]
pub fn all_pages(stream: &[u8], len: usize) -> Vec<Vec<u8>> {
    let mut sync = libogg::Sync::default();
    sync.push_bytes(stream);
    sync.push_bytes(&[0; MAX_PAGE_LEN]);
    let mut pages = Vec::new();
    loop {
        match sync.pageseek() {
            (_, Some(page)) => pages.push([page.header, page.body].concat()),
            (0, None) => break,
            _ => {}
        }
    }
    if pages.len() == len + 1 {
        pages.pop();
    }
    pages
}

/// Compares the pages that `skip_incomplete_page` finds at the end of the input with those of C.
pub fn skip_incomplete_page(stream: &[u8]) {
    let mut sync = PageSync::new();
    sync.push_bytes(stream).unwrap();
    let mut ours = Vec::new();
    loop {
        match sync.seek_page() {
            PageSeek::Page(page) => ours.push([page.header(), page.body()].concat()),
            PageSeek::Skipped(_) => {}
            PageSeek::NeedMoreData => {
                if sync.skip_incomplete_page() == 0 {
                    break;
                }
            }
        }
    }
    assert!(
        ours == all_pages(stream, ours.len()),
        "{} pages",
        ours.len()
    );
}

/// Compares the pages that `PageReader` reads with those of C.
///
/// The reader returns blocks of the given lengths in turn, and `Interrupted` for a length of 0.
#[cfg(feature = "std")]
pub fn page_reader(stream: &[u8], lens: &[usize]) {
    let mut reader = PageReader::new(Blocks {
        rest: stream,
        // Without the 1, a list of zeros would never return a byte.
        lens: lens.iter().copied().chain([1]).cycle(),
    });
    let mut ours = Vec::new();
    loop {
        match reader.next_page() {
            Ok(Some(page)) => ours.push([page.header(), page.body()].concat()),
            Ok(None) => break,
            Err(error) => assert!(matches!(error, ReadPageError::Hole(_)), "{error}"),
        }
    }
    assert!(
        ours == all_pages(stream, ours.len()),
        "{} pages",
        ours.len()
    );
}

/// Returns blocks of the given lengths, and `Interrupted` for a length of 0.
#[cfg(feature = "std")]
struct Blocks<'a, I> {
    rest: &'a [u8],
    lens: I,
}

#[cfg(feature = "std")]
impl<I: Iterator<Item = usize>> Read for Blocks<'_, I> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let len = self.lens.next().unwrap();
        if len == 0 && !self.rest.is_empty() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let len = len.min(buffer.len());
        self.rest.read(&mut buffer[..len])
    }
}

/// Runs the calls and returns the bytes of each page.
#[must_use]
pub fn encode(serial: u32, calls: &[EncodeCall]) -> Vec<Vec<u8>> {
    let mut stream = StreamEncoder::new(serial);
    let mut c_stream = libogg::EncodeStream::new(serial);
    let mut pages = Vec::new();
    for call in calls {
        if let Some(page) = encode_call(&mut stream, &mut c_stream, call) {
            pages.push([page.header, page.body].concat());
        }
        let eos = c_int::from(stream.has_last_packet());
        assert_eq!(eos, c_stream.eos(), "eos after {call:?}");
    }
    pages
}

fn encode_call(
    stream: &mut StreamEncoder,
    c_stream: &mut libogg::EncodeStream,
    call: &EncodeCall,
) -> Option<PageFacts> {
    let (ours, theirs) = match call {
        &EncodeCall::PushPacket {
            ref data,
            granule_position,
            end,
        } => {
            assert_eq!(stream.push_packet(data, granule_position, end), Ok(()));
            let ret = c_stream.packetin(data, granule_position.unwrap_or(-1), e_o_s(end));
            assert_eq!(ret, 0, "{call:?}");
            return None;
        }
        &EncodeCall::PushPacketParts {
            ref parts,
            granule_position,
            end,
        } => {
            let parts = parts.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let ours = stream.push_packet_parts(&parts, granule_position, end);
            assert_eq!(ours, Ok(()));
            let ret = c_stream.iovecin(&parts, granule_position.unwrap_or(-1), e_o_s(end));
            assert_eq!(ret, 0, "{call:?}");
            return None;
        }
        EncodeCall::NextPage => (stream.next_page(), c_stream.pageout()),
        &EncodeCall::NextPageWithFill(fill) => (
            stream.next_page_with_fill(fill),
            c_stream.pageout_fill(int(fill)),
        ),
        EncodeCall::FlushPage => (stream.flush_page(), c_stream.flush()),
        &EncodeCall::FlushPageWithFill(fill) => (
            stream.flush_page_with_fill(fill),
            c_stream.flush_fill(int(fill)),
        ),
        EncodeCall::Reset => {
            stream.reset();
            assert_eq!(c_stream.reset(), 0, "{call:?}");
            return None;
        }
        &EncodeCall::ResetWithSerial(serial) => {
            stream.reset_with_serial(serial);
            assert_eq!(c_stream.reset_serialno(serial), 0, "{call:?}");
            return None;
        }
    };
    let ours = ours.as_ref().map(page_facts);
    assert_eq!(ours, theirs, "{call:?}");
    ours
}

/// Runs calls that pack bits, and returns the bytes at the end.
#[must_use]
pub fn write_bits<O: Order>(calls: &[BitWriteCall]) -> Vec<u8> {
    let mut writer = BitWriter::<O>::new();
    let mut c_writer = libogg::BitWriter::new(O::C);
    for call in calls {
        let result = match *call {
            BitWriteCall::Write { value, bits } => {
                c_writer.write(value, bits.try_into().unwrap());
                writer.write_bits(value, bits)
            }
            BitWriteCall::Align => {
                c_writer.writealign();
                writer.align()
            }
            BitWriteCall::Copy {
                ref source,
                spare_bits,
            } => {
                let spare_bits = spare_bits.min(source.len() * 8);
                c_writer.writecopy(source, spare_bits);
                writer.copy_bits(source, (source.len() * 8 - spare_bits) as u64)
            }
            BitWriteCall::SetBitLen(part) => {
                let bits = (c_writer.max_trunc() + 1) * usize::from(part) / 0x10000;
                c_writer.writetrunc(bits);
                writer.set_bit_len(bits as u64)
            }
            BitWriteCall::Clear => {
                c_writer.reset();
                writer.clear();
                // At the start, this only returns an earlier error.
                writer.align()
            }
        };
        assert_eq!(result.is_ok(), c_writer.check() == 0, "{call:?}");
        assert_eq!(writer.byte_len(), writer.as_bytes().len(), "{call:?}");
        let ours = (writer.as_bytes().to_vec(), writer.bit_len() as c_long);
        assert_eq!(ours, c_writer.content(), "{call:?}");
    }
    writer.as_bytes().to_vec()
}

/// Runs calls that read bits.
pub fn read_bits<O: Order>(buffer: &[u8], calls: &[BitReadCall]) {
    let mut reader = BitReader::<O>::new(buffer);
    let mut c_reader = libogg::BitReader::new(O::C, buffer);
    let int = |bits: u32| c_int::try_from(bits).unwrap();
    for call in calls {
        let (ours, theirs) = match *call {
            BitReadCall::Peek(bits) => (reader.peek_bits(bits), c_reader.look(int(bits))),
            BitReadCall::PeekOne => (reader.peek_bits(1), c_reader.look1()),
            BitReadCall::Skip(bits) => {
                reader.skip_bits(bits.into());
                c_reader.adv(bits);
                (None, None)
            }
            BitReadCall::SkipOne => {
                if reader.peek_bits(1).is_some() {
                    c_reader.adv1();
                } else {
                    // `oggpack_adv1` does not check the end and counts on.
                    c_reader.adv(1);
                }
                reader.skip_bits(1);
                (None, None)
            }
            BitReadCall::Read(bits) => (reader.read_bits(bits), c_reader.read(int(bits))),
            BitReadCall::ReadOne => (reader.read_bits(1), c_reader.read1()),
        };
        // With a `long` of 32 bits, C returns -1 for this word too.
        let ours = ours.filter(|&word| c_long::BITS > 32 || word != u32::MAX);
        assert_eq!(ours, theirs, "{call:?}");
        let position = (
            long(reader.consumed_bytes()),
            reader.consumed_bits() as c_long,
        );
        assert_eq!(position, c_reader.position(), "{call:?}");
    }
}

fn e_o_s(end: EndOfStream) -> c_long {
    match end {
        EndOfStream::No => 0,
        EndOfStream::Yes => 1,
    }
}

/// No page has more bytes than an `int` can count, so the largest one stands for all above.
fn int(fill: usize) -> c_int {
    fill.try_into().unwrap_or(c_int::MAX)
}

fn long(value: usize) -> c_long {
    value.try_into().unwrap()
}

fn push_page(
    stream: &mut StreamDecoder,
    c_stream: &mut libogg::Stream,
    page: &Page<'_>,
) -> Result<(), PushPageError> {
    let result = stream.push_page(page);
    assert_ne!(result, Err(moggy::OutOfMemory.into()));
    let ours = if result.is_ok() { 0 } else { -1 };
    assert_eq!(ours, c_stream.pagein(page.header(), page.body()), "pagein");
    result
}

fn page_facts(page: &Page<'_>) -> PageFacts {
    PageFacts {
        header: page.header().to_vec(),
        body: page.body().to_vec(),
        version: page.version().into(),
        continued: page.is_continued().into(),
        bos: if page.is_first() { 2 } else { 0 },
        eos: if page.is_last() { 4 } else { 0 },
        granulepos: page.granule_position().unwrap_or(-1),
        serialno: page.serial().cast_signed(),
        pageno: page.page_number(),
        packets: page.completed_packets().try_into().unwrap(),
    }
}

fn packet_result(packet: Result<Option<Packet<'_>>, Hole>) -> (c_int, Option<PacketFacts>) {
    match packet {
        Err(Hole) => (-1, None),
        Ok(None) => (0, None),
        Ok(Some(packet)) => {
            let facts = PacketFacts {
                data: packet.data.to_vec(),
                b_o_s: if packet.is_first { 0x100 } else { 0 },
                e_o_s: if packet.is_last { 0x200 } else { 0 },
                granulepos: packet.granule_position.unwrap_or(-1),
                packetno: packet.packet_number.try_into().unwrap(),
            };
            (1, Some(facts))
        }
    }
}
