//! Draws packets from their parts, so that most of them parse.

use libfuzzer_sys::arbitrary::{Result, Unstructured};
use opurs_tools::{
    packet_parts::{Delimiter, FrameCode, PacketParts, encode_lacing_length},
    parity::SampleFormat,
};

/// The duration of the longest packet, in units of 2.5 ms.
const MAX_PACKET_UNITS: u8 = 48;
/// The highest value of the configuration and stereo bits of a TOC byte.
const LAST_CONFIG: u8 = 63;
/// The largest frame that a packet can hold.
const MAX_FRAME_BYTES: usize = 1275;
/// Bytes of the largest packet that `draw_raw_packet` takes from the input.
const MAX_RAW_PACKET: usize = 1500;
/// The most input bytes that `draw_bytes` takes before it repeats them.
const MAX_INPUT_BYTES: usize = 255;
/// The ID byte of QEXT data that fills the rest of the padding.
const QEXT_ID_BYTE: u8 = 124 << 1;
/// The ID byte of DRED data that fills the rest of the padding, and the header of the data.
const DRED_START: [u8; 3] = [126 << 1, b'D', 12];

/// Returns `len` bytes, the start of them from the input.
pub fn draw_bytes(u: &mut Unstructured<'_>, len: usize) -> Result<Vec<u8>> {
    let bytes = u.bytes(len.min(MAX_INPUT_BYTES).min(u.len()))?;
    let mut drawn: Vec<u8> = bytes.iter().copied().cycle().take(len).collect();
    drawn.resize(len, 0);
    Ok(drawn)
}

/// Returns the next bytes of the input as a packet, so that a seed can hold any packet.
pub fn draw_raw_packet(u: &mut Unstructured<'_>) -> Result<Vec<u8>> {
    let len = u.int_in_range(1..=MAX_RAW_PACKET)?;
    Ok(u.bytes(len.min(u.len()))?.to_vec())
}

/// Returns a sample format of a decoder.
pub fn draw_sample_format(u: &mut Unstructured<'_>) -> Result<SampleFormat> {
    u.choose(&[SampleFormat::I16, SampleFormat::I24, SampleFormat::F32])
        .copied()
}

/// Truncates `packet` or changes one of its bytes.
pub fn damage(u: &mut Unstructured<'_>, packet: &mut Vec<u8>) -> Result<()> {
    if packet.is_empty() {
        return Ok(());
    }
    let at = u.choose_index(packet.len())?;
    if u.arbitrary()? {
        packet.truncate(at);
    } else {
        packet[at] ^= u.int_in_range(1..=u8::MAX)?;
    }
    Ok(())
}

/// Returns the configuration and stereo bits of a TOC byte.
pub fn draw_config(u: &mut Unstructured<'_>) -> Result<u8> {
    u.int_in_range(0..=LAST_CONFIG)
}

/// Returns a packet whose TOC byte starts with the bits of `config`.
pub fn draw_packet(u: &mut Unstructured<'_>, config: u8) -> Result<Vec<u8>> {
    let count = draw_frame_count(u, config)?;
    Ok(draw_parts(u, config, count)?.encode(Delimiter::BufferEnd))
}

/// Returns a packet of `streams` streams, which mostly have the same duration.
pub fn draw_multistream_packet(u: &mut Unstructured<'_>, streams: usize) -> Result<Vec<u8>> {
    let first = draw_config(u)?;
    let first_count = draw_frame_count(u, first)?;
    let units = frame_units(first);
    let same_duration: Vec<u8> = (0..=LAST_CONFIG)
        .filter(|&config| frame_units(config) == units)
        .collect();
    let mut packet = Vec::new();
    for stream in 0..streams {
        let (config, count) = if stream == 0 {
            (first, first_count)
        } else if u.ratio(1, 32)? {
            let config = draw_config(u)?;
            (config, draw_frame_count(u, config)?)
        } else {
            (*u.choose(&same_duration)?, first_count)
        };
        let delimiter = if stream + 1 == streams {
            Delimiter::BufferEnd
        } else {
            Delimiter::LastFrameSize
        };
        packet.extend(draw_parts(u, config, count)?.encode(delimiter));
    }
    Ok(packet)
}

/// Returns the frame duration of a configuration with its stereo bit, in units of 2.5 ms.
fn frame_units(config: u8) -> u8 {
    let config = config >> 1;
    let duration = usize::from(config % 4);
    match config {
        0..=11 => [4, 8, 16, 24][duration],
        12..=15 => [4, 8, 4, 8][duration],
        _ => [1, 2, 4, 8][duration],
    }
}

/// Returns a frame count that is mostly small and valid for `config`.
fn draw_frame_count(u: &mut Unstructured<'_>, config: u8) -> Result<u8> {
    let longest = MAX_PACKET_UNITS / frame_units(config);
    match u.int_in_range(0..=15)? {
        0 => u.int_in_range(0..=63),
        1..=3 => u.int_in_range(1..=longest),
        _ => u.int_in_range(1..=longest.min(4)),
    }
}

/// Returns the parts of a packet with `count` frames.
fn draw_parts(u: &mut Unstructured<'_>, config: u8, count: u8) -> Result<PacketParts> {
    let code = match count {
        1 => *u.choose(&[FrameCode::Single, FrameCode::Equal, FrameCode::Varied])?,
        2 => *u.choose(&[
            FrameCode::EqualPair,
            FrameCode::Pair,
            FrameCode::Equal,
            FrameCode::Varied,
        ])?,
        _ => *u.choose(&[FrameCode::Equal, FrameCode::Varied])?,
    };
    let has_equal_sizes = matches!(code, FrameCode::EqualPair | FrameCode::Equal);
    let mut len = draw_frame_len(u)?;
    let mut frames = Vec::new();
    for _ in 0..count {
        frames.push(draw_bytes(u, len)?);
        if !has_equal_sizes {
            len = draw_frame_len(u)?;
        }
    }
    let padding = match code {
        FrameCode::Equal | FrameCode::Varied => draw_padding(u)?,
        _ => None,
    };
    Ok(PacketParts {
        config,
        code,
        frames,
        padding,
    })
}

fn draw_frame_len(u: &mut Unstructured<'_>) -> Result<usize> {
    match u.int_in_range(0..=7)? {
        0 => Ok(0),
        1..=4 => u.int_in_range(1..=60),
        5..=6 => u.int_in_range(0..=255),
        _ => u.int_in_range(0..=MAX_FRAME_BYTES + 1),
    }
}

/// Returns the padding of a packet: raw bytes, QEXT, DRED or a list of extensions.
fn draw_padding(u: &mut Unstructured<'_>) -> Result<Option<Vec<u8>>> {
    let mut padding = match u.int_in_range(0..=7)? {
        0..=2 => return Ok(None),
        3 => Vec::new(),
        4 => vec![QEXT_ID_BYTE],
        5 => DRED_START.to_vec(),
        _ => return draw_extension_list(u).map(Some),
    };
    let len = u.int_in_range(0..=300)?;
    padding.extend(draw_bytes(u, len)?);
    Ok(Some(padding))
}

/// Returns a list of extensions with any IDs. The IDs 0 to 2 are padding, separators and repeats.
fn draw_extension_list(u: &mut Unstructured<'_>) -> Result<Vec<u8>> {
    let mut list = Vec::new();
    for _ in 0..u.int_in_range(1..=8)? {
        let id_byte: u8 = u.arbitrary()?;
        list.push(id_byte);
        let has_length = id_byte & 1 == 1;
        let len = match id_byte >> 1 {
            32.. if has_length => {
                let len = u.int_in_range(0..=9)? * u.int_in_range(1..=30)?;
                encode_lacing_length(len, 255, &mut list);
                len
            }
            2 => 0,
            _ => usize::from(has_length),
        };
        list.extend(draw_bytes(u, len)?);
    }
    Ok(list)
}
