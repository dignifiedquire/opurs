//! Runs the same calls in moggy and in libogg, and compares every result.

use std::ffi::{c_int, c_long};

use moggy::{
    BufferFull, EndOfStream, Hole, Packet, Page, PageSeek, PageSync, PushPageError, StreamDecoder,
    StreamEncoder,
};

use crate::libogg::{self, PacketFacts, PageFacts};

/// A call of the sync state or of the stream.
#[derive(Clone, derive_more::Debug)]
pub enum Call {
    PushBytes(#[debug("{} bytes", _0.len())] Vec<u8>),
    /// Reads bytes with `read_from`, or adds them with `push_bytes` in a build without std.
    ReadFrom(#[debug("{} bytes", _0.len())] Vec<u8>),
    SeekPage,
    NextPage,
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
        }
    }
}

impl Coverage {
    fn count_page(&mut self, result: Result<(), PushPageError>) {
        self.pages += 1;
        self.refused += usize::from(result.is_err());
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
