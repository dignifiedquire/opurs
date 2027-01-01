//! Compares opurs with C merging, splitting, padding, unpadding and parsing packets.
//!
//! The input feeds an `arbitrary::Unstructured`: the configuration that most packets share comes
//! first, then up to `MAX_OPS` operations, each with its own packet or the last one.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use libfuzzer_sys::{
    arbitrary::{Result, Unstructured},
    fuzz_target,
};
use opurs::{internals::ExtensionData, packet::Packet};
use opurs_fuzz::{
    check, damage, draw_bytes, draw_config, draw_multistream_packet, draw_packet, draw_raw_packet,
};
use opurs_tools::parity::{
    PadMode, RepacketizerOp, RepacketizerPair, compare_add_extensions, compare_multistream_pad,
    compare_multistream_split, compare_multistream_unpad, compare_pad, compare_pad_with_extensions,
    compare_queries, compare_unpad,
};

const MAX_OPS: usize = 32;

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(&mut Unstructured::new(data));
});

fn run(u: &mut Unstructured<'_>) -> Result<()> {
    let mut pair = check("creation", RepacketizerPair::new());
    let config = draw_config(u)?;
    let mut packet = Vec::new();
    for _ in 0..MAX_OPS {
        if u.is_empty() {
            break;
        }
        // Half of the operations take a new packet.
        if u.arbitrary()? {
            packet = next_packet(u, config)?;
        }
        match u.int_in_range(0..=15)? {
            0..=5 => {
                let op = RepacketizerOp::Cat(packet.clone());
                check(format_args!("{op:?}"), pair.apply(&op));
            }
            6 => {
                check("init", pair.apply(&RepacketizerOp::Init));
            }
            7..=8 => packet = emit(u, &mut pair, |max_len| RepacketizerOp::Out { max_len })?,
            9..=10 => {
                let (begin, end) = if u.ratio(1, 4)? {
                    (u.int_in_range(-1..=49)?, u.int_in_range(-1..=49)?)
                } else {
                    let begin = u.int_in_range(0..=6)?;
                    (begin, begin + u.int_in_range(1..=6)?)
                };
                packet = emit(u, &mut pair, |max_len| RepacketizerOp::OutRange {
                    begin,
                    end,
                    max_len,
                })?;
            }
            11 => check(
                format_args!("queries of {packet:?}"),
                compare_queries(&packet),
            ),
            12 => {
                let len = draw_padded_len(u, &packet)?;
                check(
                    format_args!("pad of {packet:?} to {len}"),
                    compare_pad(&packet, len),
                );
            }
            13 => {
                let len = draw_padded_len(u, &packet)?;
                let mode = *u.choose(&[PadMode::Fill, PadMode::Extensions])?;
                let extensions = draw_extensions(u, &packet)?;
                check(
                    format_args!("{mode:?} pad of {packet:?} to {len} with {extensions:?}"),
                    compare_pad_with_extensions(&packet, len, mode, &extensions),
                );
                check(
                    format_args!("{extensions:?} added to {packet:?} in {len} bytes"),
                    compare_add_extensions(&packet, len, &extensions),
                );
            }
            14 => check(format_args!("unpad of {packet:?}"), compare_unpad(&packet)),
            _ => compare_multistream(u)?,
        }
    }
    Ok(())
}

/// Returns a packet from parts, rarely damaged or with another configuration, or raw bytes.
fn next_packet(u: &mut Unstructured<'_>, config: u8) -> Result<Vec<u8>> {
    let kind = u.int_in_range(0..=15)?;
    if kind == 0 {
        return draw_raw_packet(u);
    }
    let config = if kind == 1 { draw_config(u)? } else { config };
    let mut packet = draw_packet(u, config)?;
    if kind == 2 {
        damage(u, &mut packet)?;
    }
    Ok(packet)
}

/// Writes frames into a large buffer and then into one of about the needed size, and returns the
/// packet of the first.
fn emit(
    u: &mut Unstructured<'_>,
    pair: &mut RepacketizerPair,
    op: impl Fn(u16) -> RepacketizerOp,
) -> Result<Vec<u8>> {
    let ret = check(
        format_args!("{:?}", op(u16::MAX)),
        pair.apply(&op(u16::MAX)),
    );
    let packet = pair.last_packet().to_vec();
    let len = u16::try_from(ret).unwrap_or(0);
    let op = op(match u.int_in_range(0..=3)? {
        0 => return Ok(packet),
        1 => len,
        2 => len.saturating_sub(1),
        _ => u.int_in_range(0..=len)?,
    });
    check(format_args!("{op:?}"), pair.apply(&op));
    Ok(packet)
}

/// Pads and unpads a multistream packet, sometimes with a wrong stream count.
fn compare_multistream(u: &mut Unstructured<'_>) -> Result<()> {
    let streams = u.int_in_range(1..=4)?;
    let mut packet = draw_multistream_packet(u, streams)?;
    if u.ratio(1, 8)? {
        damage(u, &mut packet)?;
    }
    let streams = match u.int_in_range(0..=9)? {
        0 => streams - 1,
        1 => streams + 1,
        _ => streams,
    };
    let len = draw_padded_len(u, &packet)?;
    check(
        format_args!("pad of {packet:?} with {streams} streams to {len}"),
        compare_multistream_pad(&packet, len, streams),
    );
    check(
        format_args!("unpad of {packet:?} with {streams} streams"),
        compare_multistream_unpad(&packet, streams),
    );
    check(
        format_args!("split of {packet:?} into {streams} streams"),
        compare_multistream_split(&packet, streams),
    );
    Ok(())
}

/// Returns a length for the padded `packet`, mostly longer than it.
fn draw_padded_len(u: &mut Unstructured<'_>, packet: &[u8]) -> Result<i32> {
    let len = i32::try_from(packet.len()).unwrap_or(i32::MAX);
    Ok(match u.int_in_range(0..=7)? {
        0 => u.int_in_range(-1..=2_000)?,
        // The length byte of the padding changes at multiples of 255 bytes.
        1..=2 => len + 255 * u.int_in_range(1..=3)? + u.int_in_range(-3..=3)?,
        _ => len + u.int_in_range(0..=255)?,
    })
}

/// Returns extensions that are mostly valid, and mostly for frames of `packet`.
fn draw_extensions(u: &mut Unstructured<'_>, packet: &[u8]) -> Result<Vec<ExtensionData>> {
    let nb_frames = Packet::parse(packet).map_or(6, |packet| packet.frames().len());
    let mut extensions = Vec::new();
    for _ in 0..u.int_in_range(0..=6)? {
        let is_raw = u.ratio(1, 16)?;
        let len = if u.ratio(1, 5)? {
            u.int_in_range(0..=300)?
        } else {
            u.int_in_range(0..=4)?
        };
        let mut extension = ExtensionData {
            id: if is_raw {
                u.arbitrary()?
            } else {
                u.int_in_range(3..=127)?
            },
            frame: u.int_in_range(0..=49)?,
            data: draw_bytes(u, len)?,
        };
        if !is_raw {
            extension.frame %= nb_frames;
            if extension.id < 32 {
                extension.data.truncate(1);
            }
        }
        extensions.push(extension);
    }
    Ok(extensions)
}
