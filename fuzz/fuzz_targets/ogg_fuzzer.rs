//! Compares moggy with libogg.
//!
//! The input feeds an `arbitrary::Unstructured`. The first byte selects a part:
//! - 0: read an Ogg file in blocks
//! - 1: up to `MAX_CALLS` calls that read pages and packets
//! - 2: up to `MAX_CALLS` calls that write pages, and read them back
//! - 3: up to `MAX_BIT_CALLS` calls that pack bits, and read them back
//!
//! `moggy_tools::lockstep` makes each call on both sides, and panics if a result differs. No part
//! has a call with which C accesses memory that it does not own. `moggy/PARITY.md` lists those, and a
//! comment here says where one is left out. C needs a `long` of 64 bits, because with 32 bits, it
//! treats the last two page numbers in another way.
//!
//! No part calls `Page::write_to`, `Page::set_checksum`, `io::Write` for `PageSync`,
//! `BitWriter::default`, the access to the inner reader of a `PageReader`, the conversions into
//! `io::Error`, or `Page::new` with wrong lengths.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::{
    arbitrary::{Arbitrary, Result, Unstructured},
    fuzz_target,
};
use moggy::{EndOfStream, Lsb, Msb};
use moggy_tools::{
    libogg::{self, MAX_SKIP},
    lockstep::{self, BitReadCall, BitWriteCall, Call, EncodeCall, Lockstep},
    page::{TestPage, pattern},
};
use opurs_fuzz::{damage, draw_bytes};

const MAX_CALLS: usize = 64;
const MAX_BIT_CALLS: usize = 256;
/// The most bytes of all pages or packets of an input. No call comes near the limit of 2 GB, which
/// `PARITY.md` lists.
const MAX_BYTES: usize = 1 << 20;
/// Fits into no single page.
const MAX_PACKET: usize = 70_000;
const CAPTURE_PATTERN: &[u8] = b"OggS";
/// The length of a header without its segment table.
const FIXED_LEN: usize = 27;
/// Serial numbers and page numbers around their limits and those of an `int`.
const NUMBERS: [u32; 6] = [0, 1, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1, u32::MAX];
const POSITIONS: [i64; 6] = [0, 1, -1, -2, i64::MIN, i64::MAX];

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(&mut Unstructured::new(data));
});

fn run(u: &mut Unstructured<'_>) -> Result<()> {
    match u.int_in_range(0..=3)? {
        0 => read_file(u),
        1 => read_in_any_order(u),
        2 => write(u),
        _ => pack_bits(u),
    }
}

/// Reads the rest of the input as a file.
fn read_file(u: &mut Unstructured<'_>) -> Result<()> {
    let wrong_checksums = u.arbitrary()?;
    let find = [Call::NextPage, Call::SeekPage][usize::from(u.arbitrary::<bool>()?)].clone();
    let push = [Call::PushBytes, Call::ReadFrom][usize::from(u.arbitrary::<bool>()?)];
    let block_lens: [u16; 3] = u.arbitrary()?;
    let mut file = u.bytes(u.len())?.to_vec();
    let serial = set_checksums(&mut file, wrong_checksums);

    let mut pair = Lockstep::new(serial);
    let mut rest = &file[..];
    for len in block_lens.into_iter().cycle() {
        if rest.is_empty() {
            break;
        }
        let (block, behind) = rest.split_at((usize::from(len) + 1).min(rest.len()));
        rest = behind;
        let mut coverage = pair.run([&push(block.to_vec())]);
        loop {
            let found = pair.run([&find]);
            if found == coverage {
                break;
            }
            coverage = found;
            loop {
                let read = pair.run([&Call::NextPacket]);
                if read == coverage {
                    break;
                }
                coverage = read;
            }
        }
    }
    lockstep::skip_incomplete_page(&file);
    lockstep::page_reader(&file, &block_lens.map(usize::from));
    Ok(())
}

/// Sets the checksums of all pages, because the fuzzer cannot find them. Returns the serial number of
/// the first page.
///
/// Each bit of `wrong_checksums` leaves every eighth page as it is, so that the search behind a
/// damaged page is reached too.
fn set_checksums(file: &mut [u8], wrong_checksums: u8) -> u32 {
    let mut serial = None;
    let mut pages = 0;
    let mut at = 0;
    while let Some(found) = file.get(at..).and_then(|rest| {
        rest.windows(CAPTURE_PATTERN.len())
            .position(|bytes| bytes == CAPTURE_PATTERN)
    }) {
        at += found;
        let Some(&segments) = file.get(at + FIXED_LEN - 1) else {
            break;
        };
        let body = at + FIXED_LEN + usize::from(segments);
        let Some(table) = file.get(at + FIXED_LEN..body) else {
            break;
        };
        let end = body + table.iter().map(|&len| usize::from(len)).sum::<usize>();
        if end > file.len() {
            at += 1;
            continue;
        }
        let (header, body) = file[at..end].split_at_mut(body - at);
        serial.get_or_insert_with(|| {
            u32::from_le_bytes([header[14], header[15], header[16], header[17]])
        });
        if wrong_checksums >> (pages % 8) & 1 == 0 {
            libogg::checksum_set(header, body);
        }
        pages += 1;
        at = end;
    }
    serial.unwrap_or(0)
}

fn read_in_any_order(u: &mut Unstructured<'_>) -> Result<()> {
    let serial = draw_edge(u, NUMBERS)?;
    let mut page_number = draw_edge(u, NUMBERS)?;
    let mut pair = Lockstep::new(serial);
    let mut bytes = 0;
    for _ in 0..MAX_CALLS {
        if u.is_empty() || bytes > MAX_BYTES {
            break;
        }
        let call = match u.int_in_range(0..=21)? {
            // The body always has the length that the segment table says. C leaves its memory with any
            // other body.
            0..=3 => {
                let page = draw_page(u, serial, &mut page_number)?;
                bytes += page.segment_table.len() * 255;
                page.push()
            }
            4..=7 => {
                let (header, body) = draw_page(u, serial, &mut page_number)?.encode();
                let mut page = [header, body].concat();
                bytes += page.len();
                if u.ratio(1, 8)? {
                    damage(u, &mut page)?;
                }
                Call::PushBytes(page)
            }
            8 => {
                let len = u.int_in_range(0..=300)?;
                Call::ReadFrom(draw_bytes(u, len)?)
            }
            9..=10 => Call::NextPage,
            11 => Call::SeekPage,
            12..=14 => Call::NextPacket,
            15 => Call::PeekPacket,
            16 => Call::ResetSync,
            17 => Call::Reset,
            18 => Call::ResetWithSerial(draw_edge(u, NUMBERS)?),
            19 => Call::SetNextPageNumber(draw_edge(u, NUMBERS)?),
            20 => Call::ShrinkToFit,
            _ => Call::SkipIncompletePage,
        };
        pair.run([&call]);
    }
    Ok(())
}

/// Returns a page that mostly follows the last one.
fn draw_page(u: &mut Unstructured<'_>, serial: u32, page_number: &mut u32) -> Result<TestPage> {
    let flags = u.arbitrary()?;
    let fill = u.arbitrary()?;
    let granule_position = draw_edge(u, POSITIONS)?;
    let mut segment_table = Vec::new();
    for _ in 0..u.int_in_range(0..=3)? {
        let len = if u.arbitrary()? { 255 } else { u.arbitrary()? };
        let count = if u.arbitrary()? {
            1
        } else {
            u.int_in_range(0..=255)?
        };
        segment_table.extend(vec![len; count]);
    }
    segment_table.truncate(255);
    let (mut version, mut page_serial) = (0, serial);
    match u.int_in_range(0..=31)? {
        0 => version = u.arbitrary()?,
        1 => page_serial = draw_edge(u, NUMBERS)?,
        2 => *page_number = draw_edge(u, NUMBERS)?,
        3 => *page_number = page_number.wrapping_sub(1),
        4 => *page_number = page_number.wrapping_add(1),
        _ => {}
    }
    let page = TestPage {
        flags,
        version,
        granule_position,
        serial: page_serial,
        page_number: *page_number,
        segment_table,
        fill,
    };
    *page_number = page_number.wrapping_add(1);
    Ok(page)
}

fn write(u: &mut Unstructured<'_>) -> Result<()> {
    let serial = draw_edge(u, NUMBERS)?;
    let mut calls = Vec::new();
    let mut bytes = 0;
    while calls.len() < MAX_CALLS && !u.is_empty() && bytes < MAX_BYTES {
        calls.push(match u.int_in_range(0..=15)? {
            0..=5 => {
                let data = draw_packet(u)?;
                bytes += data.len();
                EncodeCall::PushPacket {
                    data,
                    granule_position: draw_position(u)?,
                    end: draw_end(u)?,
                }
            }
            6 => {
                let parts = (0..u.int_in_range(0..=3)?).map(|_| draw_packet(u));
                let parts = parts.collect::<Result<Vec<_>>>()?;
                bytes += parts.iter().map(Vec::len).sum::<usize>();
                EncodeCall::PushPacketParts {
                    parts,
                    granule_position: draw_position(u)?,
                    end: draw_end(u)?,
                }
            }
            7..=10 => EncodeCall::NextPage,
            11 => EncodeCall::NextPageWithFill(draw_fill(u)?),
            12 => EncodeCall::FlushPage,
            13 => EncodeCall::FlushPageWithFill(draw_fill(u)?),
            14 => EncodeCall::Reset,
            _ => EncodeCall::ResetWithSerial(draw_edge(u, NUMBERS)?),
        });
    }
    let mut pair = Lockstep::new(serial);
    for page in lockstep::encode(serial, &calls) {
        let mut coverage = pair.run(&[Call::PushBytes(page), Call::NextPage]);
        loop {
            let read = pair.run([&Call::NextPacket]);
            if read == coverage {
                break;
            }
            coverage = read;
        }
    }
    Ok(())
}

fn pack_bits(u: &mut Unstructured<'_>) -> Result<()> {
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    while writes.len() + reads.len() < MAX_BIT_CALLS && !u.is_empty() {
        match u.int_in_range(0..=15)? {
            0..=4 => writes.push(BitWriteCall::Write {
                value: u.arbitrary()?,
                bits: draw_bits(u)?,
            }),
            5 => writes.push(BitWriteCall::Align),
            6 => {
                let len = u.int_in_range(0..=300)?;
                writes.push(BitWriteCall::Copy {
                    source: draw_bytes(u, len)?,
                    // C reads behind the source if it has fewer bits than the call says.
                    spare_bits: u.int_in_range(0..=7)?,
                });
            }
            // C can cut only to bytes that it has written. Behind them, its memory is uninitialized.
            7 => writes.push(BitWriteCall::SetBitLen(u.arbitrary()?)),
            8 => writes.push(BitWriteCall::Clear),
            9..=11 => reads.push(BitReadCall::Read(draw_bits(u)?)),
            12 => reads.push(BitReadCall::Peek(draw_bits(u)?)),
            13 => reads.push(BitReadCall::Skip(if u.ratio(1, 32)? {
                // Behind this limit, the `int` of C overflows.
                u.int_in_range(0..=MAX_SKIP)?
            } else {
                u.int_in_range(0..=40)?
            })),
            14 => reads.push(BitReadCall::SkipOne),
            _ => reads.push(
                [BitReadCall::ReadOne, BitReadCall::PeekOne][usize::from(u.arbitrary::<bool>()?)],
            ),
        }
    }
    lockstep::read_bits::<Lsb>(&lockstep::write_bits::<Lsb>(&writes), &reads);
    lockstep::read_bits::<Msb>(&lockstep::write_bits::<Msb>(&writes), &reads);
    Ok(())
}

/// Returns one of `edges` in three of four cases, because random values almost never hit them.
fn draw_edge<'a, T: Arbitrary<'a> + Copy>(u: &mut Unstructured<'a>, edges: [T; 6]) -> Result<T> {
    match edges.get(u.int_in_range(0..=7_usize)?) {
        Some(edge) => Ok(*edge),
        None => u.arbitrary(),
    }
}

fn draw_position(u: &mut Unstructured<'_>) -> Result<Option<i64>> {
    if u.arbitrary()? {
        draw_edge(u, POSITIONS).map(Some)
    } else {
        Ok(None)
    }
}

/// Returns a packet of any length from a few bytes of the input.
fn draw_packet(u: &mut Unstructured<'_>) -> Result<Vec<u8>> {
    let len = match u.int_in_range(0..=3)? {
        0 => u.int_in_range(0..=255)?,
        1 => *u.choose(&[0, 254, 255, 256, 510, 1024, 4096, 65_024, 65_025, 65_026])?,
        2 => u.int_in_range(0..=2000)?,
        _ => u.int_in_range(0..=MAX_PACKET)?,
    };
    Ok(pattern(u.arbitrary()?, len))
}

fn draw_end(u: &mut Unstructured<'_>) -> Result<EndOfStream> {
    Ok(if u.ratio(1, 16)? {
        EndOfStream::Yes
    } else {
        EndOfStream::No
    })
}

/// Returns the number of body bytes at which a page is full.
fn draw_fill(u: &mut Unstructured<'_>) -> Result<usize> {
    if u.arbitrary()? {
        u.choose(&[0, 1, 4096, 65_025, usize::MAX]).copied()
    } else {
        u.int_in_range(0..=MAX_PACKET)
    }
}

/// Returns a number of bits, which is rarely too large for a word.
fn draw_bits(u: &mut Unstructured<'_>) -> Result<u32> {
    if u.ratio(1, 64)? {
        u.int_in_range(33..=64)
    } else {
        u.int_in_range(0..=32)
    }
}
