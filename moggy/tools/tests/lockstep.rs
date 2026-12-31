//! Compares random calls with libogg.

use std::ffi::c_long;
#[cfg(feature = "std")]
use std::io::{self, Read};

use moggy::{EndOfStream, Lsb, Msb, Page, PageSeek, PageSync, StreamDecoder};
use moggy_tools::{
    libogg::{self, MAX_SKIP},
    lockstep::{
        BitReadCall, BitWriteCall, Call, Coverage, EncodeCall, Lockstep, encode, read_bits,
        write_bits,
    },
};
use proptest::{
    collection::vec,
    prelude::*,
    sample::{Index, select},
    strategy::ValueTree,
    test_runner::TestRunner,
};

const SERIAL: u32 = 7;
const HAS_LONG_OF_32_BITS: bool = size_of::<c_long>() == 4;
/// The longest page.
const MAX_PAGE_LEN: usize = 27 + 255 + 255 * 255;

#[derive(Clone, Debug)]
struct TestPage {
    flags: u8,
    version: u8,
    granule_position: i64,
    serial: u32,
    page_number: u32,
    segment_table: Vec<u8>,
    fill: u8,
}

impl TestPage {
    fn encode(&self) -> (Vec<u8>, Vec<u8>) {
        let mut header = b"OggS".to_vec();
        header.extend([self.version, self.flags]);
        header.extend(self.granule_position.to_le_bytes());
        header.extend(self.serial.to_le_bytes());
        header.extend(self.page_number.to_le_bytes());
        header.extend([0; 4]);
        header.push(self.segment_table.len().try_into().unwrap());
        header.extend(&self.segment_table);
        let len = self.segment_table.iter().copied().map(usize::from).sum();
        // Some bodies contain capture patterns.
        let body: Vec<u8> = (0..=255_u8)
            .cycle()
            .map(|i| match self.fill {
                0 => b"OggS"[usize::from(i % 4)],
                fill => fill.wrapping_mul(i),
            })
            .take(len)
            .collect();
        libogg::checksum_set(&mut header, &body);
        (header, body)
    }

    fn push(&self) -> Call {
        let (header, body) = self.encode();
        Call::PushPage { header, body }
    }
}

fn numbered_page(page_number: u32) -> TestPage {
    TestPage {
        flags: 0,
        version: 0,
        granule_position: 1,
        serial: SERIAL,
        page_number,
        segment_table: vec![10],
        fill: 1,
    }
}

fn serial() -> impl Strategy<Value = u32> {
    prop_oneof![8 => Just(SERIAL), 1 => Just(u32::MAX), 1 => any::<u32>()]
}

/// The numbers from which pages count up. With a `long` of 32 bits, C treats the last two numbers in
/// another way, and `the_page_number_with_a_long_of_32_bits` covers them.
fn first_page_number() -> impl Strategy<Value = u32> {
    if HAS_LONG_OF_32_BITS {
        prop_oneof![6 => Just(0), 1 => 0..u32::MAX - 100].boxed()
    } else {
        prop_oneof![6 => Just(0), 1 => any::<u32>(), 2 => u32::MAX - 6..=u32::MAX].boxed()
    }
}

fn segment_table() -> impl Strategy<Value = Vec<u8>> {
    let len = prop_oneof![4 => Just(255), 1 => Just(0), 1 => Just(254), 4 => any::<u8>()];
    prop_oneof![
        8 => vec(len, 0..8),
        1 => vec(prop_oneof![9 => Just(255), 1 => any::<u8>()], 200..=255),
    ]
}

/// Pages that mostly follow each other.
fn pages() -> impl Strategy<Value = Vec<TestPage>> {
    let step = prop_oneof![12 => Just(1_u32), 1 => Just(0), 1 => 2..5_u32, 1 => any::<u32>()];
    let version = prop_oneof![20 => Just(0), 1 => any::<u8>()];
    let flags = prop_oneof![3 => Just(0), 3 => Just(1), 1 => any::<u8>()];
    let position = prop_oneof![3 => 0..100_000_i64, 1 => Just(-1), 1 => any::<i64>()];
    let page = (
        flags,
        version,
        position,
        serial(),
        segment_table(),
        any::<u8>(),
    )
        .prop_map(
            |(flags, version, granule_position, serial, segment_table, fill)| TestPage {
                flags,
                version,
                granule_position,
                serial,
                page_number: 0,
                segment_table,
                fill,
            },
        );
    (first_page_number(), vec((page, step), 1..12)).prop_map(|(mut page_number, pages)| {
        let numbered = pages.into_iter().map(|(page, step)| {
            let page = TestPage {
                page_number,
                ..page
            };
            page_number = page_number.wrapping_add(step);
            if HAS_LONG_OF_32_BITS && page_number >= u32::MAX - 1 {
                page_number = 0;
            }
            page
        });
        numbered.collect()
    })
}

#[derive(Clone, Debug)]
enum Damage {
    Flip { at: Index, bits: u8 },
    Remove { at: Index, len: usize },
    Insert { at: Index, bytes: Vec<u8> },
}

impl Damage {
    fn apply(self, data: &mut Vec<u8>) {
        match self {
            Self::Flip { at, bits } => {
                let at = at.index(data.len() + 1);
                if let Some(byte) = data.get_mut(at) {
                    *byte ^= bits;
                }
            }
            Self::Remove { at, len } => {
                let at = at.index(data.len() + 1);
                data.drain(at..(at + len).min(data.len()));
            }
            Self::Insert { at, bytes } => {
                let at = at.index(data.len() + 1);
                data.splice(at..at, bytes);
            }
        }
    }
}

/// The bytes of pages, some of them damaged.
fn stream() -> impl Strategy<Value = Vec<u8>> {
    let garbage = prop_oneof![
        vec(any::<u8>(), 1..40),
        vec(prop_oneof![Just(b'O'), Just(b'g'), Just(b'S')], 1..40),
        Just(b"OggS".to_vec()),
        // The header of a page with the longest body.
        Just([&b"OggS"[..], &[0; 22], &[255; 256]].concat()),
    ];
    let index = any::<Index>;
    let damage = prop_oneof![
        (index(), 1..=255_u8).prop_map(|(at, bits)| Damage::Flip { at, bits }),
        (index(), 1..200_usize).prop_map(|(at, len)| Damage::Remove { at, len }),
        (index(), garbage).prop_map(|(at, bytes)| Damage::Insert { at, bytes }),
    ];
    let damages = prop_oneof![2 => Just(vec![]), 3 => vec(damage, 1..5)];
    (pages(), damages).prop_map(|(pages, damages)| {
        let pages = pages.iter().flat_map(|page| <[_; 2]>::from(page.encode()));
        let mut data = pages.collect::<Vec<_>>().concat();
        for damage in damages {
            damage.apply(&mut data);
        }
        data
    })
}

/// The bytes of pages, cut into blocks of any length.
fn blocks() -> impl Strategy<Value = Vec<Call>> {
    let len = prop_oneof![1..40_usize, 1..5000_usize, Just(70_000)];
    let read: [fn(Vec<u8>) -> Call; 2] = [Call::PushBytes, Call::ReadFrom];
    let read = select(read.to_vec());
    (stream(), vec((len, read), 1..40)).prop_map(|(stream, reads)| {
        let min_len = stream.len() / 200;
        let mut rest = &stream[..];
        let mut blocks = Vec::new();
        for (len, read) in reads.into_iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (block, behind) = rest.split_at(len.max(min_len).min(rest.len()));
            blocks.push(read(block.to_vec()));
            rest = behind;
        }
        blocks
    })
}

/// Calls in any order. The blocks of a stream arrive in their order between other calls.
fn calls() -> impl Strategy<Value = Vec<Call>> {
    let next_page_number = if HAS_LONG_OF_32_BITS {
        (0..1000_u32).boxed()
    } else {
        prop_oneof![0..5_u32, any::<u32>()].boxed()
    };
    let call = prop_oneof![
        8 => Just(Call::SeekPage),
        8 => Just(Call::NextPage),
        12 => Just(Call::NextPacket),
        4 => Just(Call::PeekPacket),
        1 => Just(Call::PushBytes(vec![])),
        1 => Just(Call::ResetSync),
        1 => Just(Call::Reset),
        1 => serial().prop_map(Call::ResetWithSerial),
        1 => next_page_number.prop_map(Call::SetNextPageNumber),
        4 => Just(Call::ShrinkToFit),
    ];
    (blocks(), pages(), vec(vec(call, 0..8), 1..40)).prop_map(|(blocks, pages, others)| {
        let mut pages = pages.iter().map(TestPage::push);
        let mut others = others.into_iter().cycle();
        let mut calls = Vec::new();
        for (i, block) in blocks.into_iter().enumerate() {
            calls.push(block);
            calls.extend(others.next().unwrap());
            if i % 7 == 6 {
                calls.extend(pages.next());
            }
        }
        for _ in 0..30 {
            calls.extend([Call::NextPage, Call::NextPacket, Call::NextPacket]);
        }
        calls.extend(pages.flat_map(|page| [page, Call::NextPacket, Call::NextPacket]));
        calls
    })
}

/// Reads a stream to the end without other calls, so that packets go over many pages.
fn plain_calls() -> impl Strategy<Value = Vec<Call>> {
    blocks().prop_map(|blocks| {
        let mut calls = vec![Call::Reset];
        for block in blocks {
            calls.push(block);
            for _ in 0..3 {
                calls.extend([Call::NextPage, Call::PeekPacket]);
                calls.extend([const { Call::NextPacket }; 4]);
            }
        }
        calls
    })
}

fn packet_data() -> impl Strategy<Value = Vec<u8>> {
    let len = prop_oneof![
        3 => 0..4_usize,
        3 => 250..260_usize,
        3 => 0..1500_usize,
        1 => Just(65_025),
        1 => 0..200_000_usize,
    ];
    (len, any::<u8>()).prop_map(|(len, step)| {
        let bytes = (0..=255_u8).cycle().map(|i| step.wrapping_mul(i));
        bytes.take(len).collect()
    })
}

fn packet(end: impl Strategy<Value = EndOfStream>) -> impl Strategy<Value = EncodeCall> {
    let parts = prop_oneof![
        4 => packet_data().prop_map(|data| vec![data]),
        1 => vec(packet_data(), 0..4),
    ];
    (parts, any::<Option<i64>>(), end).prop_map(|(mut parts, granule_position, end)| {
        if parts.len() == 1 {
            EncodeCall::PushPacket {
                data: parts.remove(0),
                granule_position,
                end,
            }
        } else {
            EncodeCall::PushPacketParts {
                parts,
                granule_position,
                end,
            }
        }
    })
}

fn next_page() -> impl Strategy<Value = EncodeCall> {
    let fill = || prop_oneof![0..3_usize, 0..70_000_usize, any::<usize>()];
    prop_oneof![
        6 => Just(EncodeCall::NextPage),
        3 => fill().prop_map(EncodeCall::NextPageWithFill),
        1 => Just(EncodeCall::FlushPage),
        1 => fill().prop_map(EncodeCall::FlushPageWithFill),
    ]
}

fn encode_calls() -> impl Strategy<Value = Vec<EncodeCall>> {
    let end = prop_oneof![30 => Just(EndOfStream::No), 1 => Just(EndOfStream::Yes)];
    let call = prop_oneof![
        80 => packet(end),
        60 => next_page(),
        1 => Just(EncodeCall::Reset),
        1 => any::<u32>().prop_map(EncodeCall::ResetWithSerial),
    ];
    vec(call, 0..120)
}

/// Returns the pages that C finds, also behind a damaged header at the end.
///
/// C finds those only if as many bytes follow as the header announces. So many zeros also complete a
/// last page that lost only zeros, and `len` tells whether it counts.
fn all_pages(stream: &[u8], len: usize) -> Vec<Vec<u8>> {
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

fn bit_write_calls() -> impl Strategy<Value = Vec<BitWriteCall>> {
    let bits = prop_oneof![300 => 0..=32_u32, 1 => 33..100_u32];
    let source = prop_oneof![vec(any::<u8>(), 0..20), vec(any::<u8>(), 0..700)];
    let call = prop_oneof![
        40 => (any::<u32>(), bits).prop_map(|(value, bits)| BitWriteCall::Write { value, bits }),
        3 => Just(BitWriteCall::Align),
        6 => (source, 0..8_usize)
            .prop_map(|(source, spare_bits)| BitWriteCall::Copy { source, spare_bits }),
        3 => any::<u16>().prop_map(BitWriteCall::Truncate),
        1 => Just(BitWriteCall::Clear),
    ];
    vec(call, 0..200)
}

fn bit_read_calls() -> impl Strategy<Value = Vec<BitReadCall>> {
    let bits = || prop_oneof![100 => 0..=32_u32, 1 => 33..100_u32];
    let skip = prop_oneof![100 => 0..50_u32, 1 => 0..=MAX_SKIP];
    let call = prop_oneof![
        4 => bits().prop_map(BitReadCall::Peek),
        2 => Just(BitReadCall::PeekOne),
        2 => skip.prop_map(BitReadCall::Skip),
        2 => Just(BitReadCall::SkipOne),
        8 => bits().prop_map(BitReadCall::Read),
        2 => Just(BitReadCall::ReadOne),
    ];
    vec(call, 0..100)
}

proptest! {
    #[test]
    fn calls_in_any_order(calls in calls()) {
        Lockstep::new(SERIAL).run(&calls);
    }

    #[test]
    fn reading_to_the_end(calls in plain_calls()) {
        Lockstep::new(SERIAL).run(&calls);
    }

    #[test]
    fn encoding_in_any_order(serial: u32, calls in encode_calls()) {
        let _ = encode(serial, &calls);
    }

    #[test]
    fn written_packets_are_read_back(
        calls in vec((packet(Just(EndOfStream::No)), vec(next_page(), 0..3)), 0..40),
        last in packet(Just(EndOfStream::Yes)),
    ) {
        let mut calls = calls.into_iter().flat_map(|(packet, pages)| {
            [vec![packet], pages].concat()
        }).collect::<Vec<_>>();
        calls.push(last);
        let written = calls.iter().filter_map(|call| match call {
            EncodeCall::PushPacket { data, .. } => Some(data.clone()),
            EncodeCall::PushPacketParts { parts, .. } => Some(parts.concat()),
            _ => None,
        });
        let written = written.collect::<Vec<_>>();
        let len = written.iter().map(Vec::len).sum::<usize>();
        calls.extend(vec![EncodeCall::NextPage; written.len() + len / 60_000 + 1]);
        let pages = encode(SERIAL, &calls);

        let mut stream = StreamDecoder::new(SERIAL);
        let mut read = Vec::new();
        for page in &pages {
            let (header, body) = page.split_at(27 + usize::from(page[26]));
            stream.push_page(&Page::new(header, body).unwrap()).unwrap();
            while let Some(packet) = stream.next_packet().unwrap() {
                prop_assert_eq!(packet.is_first, read.is_empty());
                prop_assert_eq!(packet.is_last, read.len() + 1 == written.len());
                read.push(packet.data.to_vec());
            }
        }
        prop_assert!(read == written, "{} of {} packets", read.len(), written.len());

        let calls = pages.into_iter().flat_map(|page| {
            let packets = vec![Call::NextPacket; usize::from(page[26]) + 1];
            [vec![Call::PushBytes(page), Call::NextPage], packets].concat()
        });
        let coverage = Lockstep::new(SERIAL).run(&calls.collect::<Vec<_>>());
        prop_assert_eq!(coverage.packets, written.len());
    }

    #[test]
    fn writing_bits(calls in bit_write_calls()) {
        write_bits::<Lsb>(&calls);
        write_bits::<Msb>(&calls);
    }

    #[test]
    fn reading_bits(buffer in vec(any::<u8>(), 0..100), calls in bit_read_calls()) {
        read_bits::<Lsb>(&buffer, &calls);
        read_bits::<Msb>(&buffer, &calls);
    }

    #[test]
    fn set_checksum(mut header in vec(any::<u8>(), 26..400), body in vec(any::<u8>(), 0..900)) {
        let mut theirs = header.clone();
        libogg::checksum_set(&mut theirs, &body);
        prop_assert_eq!(Page::set_checksum(&mut header, &body), Ok(()));
        prop_assert_eq!(header, theirs);
    }

    #[test]
    fn skip_incomplete_page(stream in stream()) {
        let mut sync = PageSync::new();
        sync.push_bytes(&stream).unwrap();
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
        prop_assert_eq!(&ours, &all_pages(&stream, ours.len()));
    }

    #[cfg(feature = "std")]
    #[test]
    fn page_reader(stream in stream(), lens in vec(0..5000_usize, 1..40)) {
        let mut reader = moggy::PageReader::new(Blocks {
            rest: &stream,
            // Without the 1, a list of zeros would never return a byte.
            lens: lens.into_iter().chain([1]).cycle(),
        });
        let mut ours = Vec::new();
        loop {
            match reader.next_page() {
                Ok(Some(page)) => ours.push([page.header(), page.body()].concat()),
                Ok(None) => break,
                Err(error) => prop_assert!(matches!(error, moggy::ReadPageError::Hole(_))),
            }
        }
        prop_assert_eq!(&ours, &all_pages(&stream, ours.len()));
    }
}

#[test]
fn the_calls_reach_every_result() {
    let mut runner = TestRunner::deterministic();
    let mut sum = Coverage::default();
    for _ in 0..100 {
        let calls = calls().new_tree(&mut runner).unwrap().current();
        let coverage = Lockstep::new(SERIAL).run(&calls);
        sum.pages += coverage.pages;
        sum.skipped += coverage.skipped;
        sum.refused += coverage.refused;
        sum.packets += coverage.packets;
        sum.holes += coverage.holes;
    }
    assert!(
        sum.pages > 500 && sum.skipped > 100 && sum.refused > 50,
        "{sum:?}"
    );
    assert!(sum.packets > 300 && sum.holes > 100, "{sum:?}");
}

#[test]
fn a_page_needs_four_packets_with_more_than_4096_bytes() {
    let packet = |len| EncodeCall::PushPacket {
        data: vec![1; len],
        granule_position: Some(1),
        end: EndOfStream::No,
    };
    for (lens, pages) in [
        (&[1024, 1024, 1024, 1024, 1][..], 0),
        (&[1024, 1024, 1024, 1025, 1], 1),
        (&[1024, 1024, 1024, 1025], 0),
        (&[2048, 2048, 2048, 1], 0),
    ] {
        let mut calls = vec![packet(1), EncodeCall::NextPage];
        calls.extend(lens.iter().copied().map(packet));
        calls.push(EncodeCall::NextPage);
        assert_eq!(encode(SERIAL, &calls).len(), 1 + pages, "{lens:?}");
    }
}

// The system hands out the memory of the zeros only when something writes to it, and nothing does.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_full_buffer_is_empty_afterwards() {
    let (header, body) = numbered_page(0).encode();
    let page = [header, body].concat();
    let max = usize::try_from(i32::MAX - 4096).unwrap();
    let calls = [
        Call::PushBytes(page[..10].to_vec()),
        Call::PushBytes(vec![0; max - 10 + 1]),
        Call::PushBytes(page),
        Call::NextPage,
        Call::NextPacket,
    ];
    let coverage = Lockstep::new(SERIAL).run(&calls);
    assert_eq!((coverage.skipped, coverage.packets), (0, 1));
}

#[test]
#[cfg_attr(
    any(windows, target_pointer_width = "32"),
    ignore = "C has a long of 32 bits"
)]
fn the_page_number_does_not_wrap() {
    for (page_numbers, holes) in [
        ([u32::MAX, 0], 1),
        ([u32::MAX - 1, u32::MAX], 0),
        ([u32::MAX - 1, 0], 1),
    ] {
        let mut calls = vec![Call::Reset];
        calls.extend(page_numbers.map(|page_number| numbered_page(page_number).push()));
        calls.extend([const { Call::NextPacket }; 4]);
        let coverage = Lockstep::new(SERIAL).run(&calls);
        assert_eq!(coverage.holes, holes, "{page_numbers:x?}");
    }
}

#[test]
#[cfg_attr(
    not(any(windows, target_pointer_width = "32")),
    ignore = "C has a long of 64 bits"
)]
fn the_page_number_with_a_long_of_32_bits() {
    for (page_numbers, ours, theirs) in [
        ([u32::MAX, 0], 1, 0),
        ([u32::MAX - 1, 0], 1, 0),
        ([u32::MAX - 1, u32::MAX], 0, 0),
        ([u32::MAX - 2, 0], 1, 1),
    ] {
        let mut stream = StreamDecoder::new(SERIAL);
        let mut c_stream = libogg::Stream::new(SERIAL);
        stream.reset();
        c_stream.reset();
        for page_number in page_numbers {
            let (header, body) = numbered_page(page_number).encode();
            stream
                .push_page(&Page::new(&header, &body).unwrap())
                .unwrap();
            assert_eq!(c_stream.pagein(&header, &body), 0);
        }
        let our_holes = (0..4).filter(|_| stream.next_packet().is_err()).count();
        let their_holes = (0..4).filter(|_| c_stream.packetout().0 < 0).count();
        assert_eq!(
            (our_holes, their_holes),
            (ours, theirs),
            "{page_numbers:x?}"
        );
    }
}
