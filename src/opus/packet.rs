//! Opus packet parsing and signal processing utilities.
//!
//! Upstream C: `src/opus.c`

use crate::{arch::Arch, error::Error};

/// Applies soft-clipping to bring a float signal within `[-1, 1]`.
///
/// Upstream behavior notes (ported from `src/opus.c`):
/// - Input is first clamped to `[-2, 2]`, the domain supported by the
///   non-linearity.
/// - The previous-frame `declip_mem` state is continued first to avoid
///   derivative discontinuities between frames.
/// - When clipping is needed, coefficient `a` is chosen so
///   `maxval + a*maxval^2 = 1`, with a tiny safety boost to keep outputs
///   within range under aggressive math optimizations.
/// - A startup ramp is applied in the special no-initial-zero-crossing case to
///   avoid a boundary discontinuity.
///
/// - `pcm`: Input PCM and modified PCM
/// - `frame_size`: Number of samples per channel to process
/// - `channels`: Number of channels
/// - `softclip_mem`: State memory for the soft clipping process (one float per channel, initialized to zero)
///
/// Upstream C: src/opus.c:opus_pcm_soft_clip_impl
pub(crate) fn opus_pcm_soft_clip_impl(
    pcm: &mut [f32],
    frame_size: usize,
    channels: usize,
    softclip_mem: &mut [f32],
    arch: Arch,
) {
    let _ = arch;

    if channels < 1 || frame_size < 1 {
        return;
    }

    // First thing: saturate everything to +/- 2 which is the highest level our
    // non-linearity can handle. At the point where the signal reaches +/-2,
    // the derivative will be zero anyway, so this doesn't introduce any
    // discontinuity in the derivative.
    // Upstream's FMAX and FMIN are comparisons that keep a NaN sample; `f32::max` and `f32::min`
    // would replace it with a bound.
    for sample in pcm[..frame_size * channels].iter_mut() {
        let floored = if -2.0f32 > *sample { -2.0 } else { *sample };
        *sample = if 2.0f32 < floored { 2.0 } else { floored };
    }

    for c in 0..channels {
        let x = &mut pcm[c..];
        let mut a = softclip_mem[c];

        // Continue applying the non-linearity from the previous frame to avoid
        // any discontinuity.
        for i in 0..frame_size {
            if x[i * channels] * a >= 0. {
                break;
            }
            x[i * channels] = x[i * channels] + a * x[i * channels] * x[i * channels];
        }

        let mut curr = 0;
        let x0 = x[0];
        loop {
            let mut i = curr;
            while i < frame_size {
                if x[i * channels] > 1. || x[i * channels] < -1. {
                    break;
                }
                i += 1;
            }
            if i == frame_size {
                a = 0.;
                break;
            }
            let mut peak_pos = i;
            let mut end = i;
            let mut start = end;
            let mut maxval = x[i * channels].abs();

            // Look for first zero crossing before clipping
            while start > 0 && x[i * channels] * x[(start - 1) * channels] >= 0. {
                start -= 1;
            }
            // Look for first zero crossing after clipping
            while end < frame_size && x[i * channels] * x[end * channels] >= 0. {
                if x[end * channels].abs() > maxval {
                    maxval = x[end * channels].abs();
                    peak_pos = end;
                }
                end += 1;
            }
            // Detect the special case where we clip before the first zero crossing
            let special = (start == 0 && x[i * channels] * x[0] >= 0.) as i32;
            // Compute a such that maxval + a*maxval^2 = 1
            a = (maxval - 1.) / (maxval * maxval);
            // Slightly boost "a" by 2^-22. This is just enough to ensure -ffast-math
            // does not cause output values larger than +/-1, but small enough not
            // to matter even for 24-bit output.
            a += a * 2.4e-7f32;
            if x[i * channels] > 0. {
                a = -a;
            }
            // Apply soft clipping
            for i in start..end {
                x[i * channels] = x[i * channels] + a * x[i * channels] * x[i * channels];
            }

            if special != 0 && peak_pos >= 2 {
                // Add a linear ramp from the first sample to the signal peak.
                // This avoids a discontinuity at the beginning of the frame.
                let mut offset = x0 - x[0];
                let delta = offset / peak_pos as f32;

                for i in curr..peak_pos {
                    offset -= delta;
                    x[i * channels] += offset;
                    x[i * channels] = (-1.0f32).max((1.0f32).min(x[i * channels]));
                }
            }
            curr = end;
            if curr == frame_size {
                break;
            }
        }
        softclip_mem[c] = a;
    }
}

/// Applies soft clipping to interleaved float PCM in-place.
///
/// This is the public wrapper over the core soft-clipping routine and carries
/// softclip state across calls in `softclip_mem`.
///
/// Upstream C: include/opus.h:opus_pcm_soft_clip
pub fn opus_pcm_soft_clip(
    pcm: &mut [f32],
    frame_size: usize,
    channels: usize,
    softclip_mem: &mut [f32],
) {
    opus_pcm_soft_clip_impl(pcm, frame_size, channels, softclip_mem, Arch::default());
}

/// Encode a frame size in Opus variable-length size format.
///
/// Uses the same 1-byte / 2-byte encoding rules as upstream packet parsing.
///
/// Upstream C: src/opus.c:encode_size
pub fn encode_size(size: i32, data: &mut [u8]) -> usize {
    if size < 252 {
        data[0] = size as u8;
        1
    } else {
        data[0] = (252 + (size & 0x3)) as u8;
        data[1] = ((size - data[0] as i32) >> 2) as u8;
        2
    }
}

/// Parse a variable-length frame size field.
///
/// Returns bytes consumed (`1` or `2`) or `-1` on malformed/truncated input.
///
/// Upstream C: src/opus.c:parse_size
fn parse_size(data: &[u8], len: i32, size: &mut i16) -> i32 {
    if len < 1 {
        *size = -1;
        -1
    } else if data[0] < 252 {
        *size = data[0] as _;
        1
    } else if len < 2 {
        *size = -1;
        -1
    } else {
        *size = 4 * (data[1] as i16) + (data[0] as i16);
        2
    }
}

/// Gets the number of samples per frame from an Opus packet.
///
/// - `data`: The first byte of an opus packet.
/// - `fs`: Sampling rate in Hz.
///   This must be a multiple of 400, or inaccurate results will be returned.
///
/// Returns the number of samples per frame.
///
/// Upstream C: include/opus.h:opus_packet_get_samples_per_frame
pub fn opus_packet_get_samples_per_frame(data: u8, fs: i32) -> i32 {
    if data & 0x80 != 0 {
        let audiosize = data as i32 >> 3 & 0x3;
        (fs << audiosize) / 400
    } else if data as i32 & 0x60 == 0x60 {
        if data as i32 & 0x8 != 0 {
            fs / 50
        } else {
            fs / 100
        }
    } else {
        let audiosize = data as i32 >> 3 & 0x3;
        if audiosize == 3 {
            fs * 60 / 1000
        } else {
            (fs << audiosize) / 100
        }
    }
}

/// Parses internal opus packets according to
/// <https://www.rfc-editor.org/rfc/rfc6716#section-3>
///
/// Upstream parsing structure (`src/opus.c:opus_packet_parse_impl`):
/// - TOC code 0: one frame
/// - TOC code 1: two CBR frames
/// - TOC code 2: two VBR frames
/// - TOC code 3: N frames (CBR or VBR), optional padding, optional
///   self-delimited trailing length
///
/// Returns:
/// - positive frame count on success
/// - negative `OPUS_*` code on invalid packet or bad arguments
///
/// Upstream C: src/opus.c:opus_packet_parse_impl
pub fn opus_packet_parse_impl(
    data: &[u8],
    self_delimited: bool,
    out_toc: Option<&mut u8>,
    mut frames: Option<&mut [usize]>,
    size: &mut [i16],
    payload_offset: Option<&mut i32>,
    packet_offset: Option<&mut i32>,
    mut padding_out: Option<&mut i32>,
) -> i32 {
    let len = data.len() as i32;
    if len < 0 {
        return Error::BadArg as i32;
    }
    assert!(
        len as usize <= data.len(),
        "len too large {} > {}",
        len,
        data.len()
    );
    if let Some(padding_out) = padding_out.as_mut() {
        **padding_out = 0;
    }

    if data.is_empty() || len == 0 {
        return Error::InvalidPacket as i32;
    }

    // the number of encoded frames
    let count: i32;
    let mut is_cbr = false;
    // the number of padding bytes
    let mut pad: i32 = 0;

    let framesize = opus_packet_get_samples_per_frame(data[0], 48000);

    // the table of content byte
    let toc = data[0];

    let mut data = &data[1..];
    let mut len = len - 1;
    let mut offset = 1;
    let mut last_size = len;

    match toc as i32 & 0x3 {
        0 => {
            // One frame
            count = 1;
        }
        1 => {
            // Two CBR frames
            count = 2;
            is_cbr = true;
            if !self_delimited {
                if len & 0x1 != 0 {
                    return Error::InvalidPacket as i32;
                }
                last_size = len / 2;
                // If last_size doesn't fit in size[0], we'll catch it later
                size[0] = last_size as i16;
            }
        }
        2 => {
            // Two VBR frames
            count = 2;
            let bytes = parse_size(data, len, &mut size[0]);
            len -= bytes;
            if size[0] < 0 || size[0] as i32 > len {
                return Error::InvalidPacket as i32;
            }
            data = &data[bytes as usize..];
            offset += bytes as usize;
            last_size = len - size[0] as i32;
        }
        _ => {
            // Multiple CBR/VBR frames (from 0 to 120 ms)
            if len < 1 {
                return Error::InvalidPacket as i32;
            }
            // Number of frames encoded in bits 0 to 5
            let ch = data[0];
            data = &data[1..];
            offset += 1;
            count = ch as i32 & 0x3f;
            if count <= 0 || framesize * count > 5760 {
                return Error::InvalidPacket as i32;
            }
            len -= 1;

            // Padding flag is bit 6
            let has_padding = ch & 0x40 != 0;
            if has_padding {
                loop {
                    if len <= 0 {
                        return Error::InvalidPacket as i32;
                    }
                    let p = data[0] as _;
                    data = &data[1..];
                    offset += 1;
                    len -= 1;

                    let padding_bytes = if p == 255 { 254 } else { p };
                    len -= padding_bytes;
                    pad += padding_bytes;

                    // any padding length < 255 indicates the last padding length
                    if p < 255 {
                        break;
                    }
                }
            }
            if len < 0 {
                return Error::InvalidPacket as i32;
            }

            // VBR flag is bit 7
            is_cbr = ch as i32 & 0x80 == 0;
            if !is_cbr {
                // VBR case
                last_size = len;
                for i in 0..count - 1 {
                    let bytes = parse_size(data, len, &mut size[i as usize]);
                    len -= bytes;
                    if (size[i as usize] as i32) < 0 || size[i as usize] as i32 > len {
                        return Error::InvalidPacket as i32;
                    }
                    data = &data[bytes as usize..];
                    offset += bytes as usize;
                    last_size -= bytes + size[i as usize] as i32;
                }
                if last_size < 0 {
                    return Error::InvalidPacket as i32;
                }
            } else if !self_delimited {
                // CBR case
                last_size = len / count;
                if last_size * count != len {
                    return Error::InvalidPacket as i32;
                }
                for i in 0..count - 1 {
                    size[i as usize] = last_size as i16;
                }
            }
        }
    }

    // Self-delimited framing has an extra size for the last frame.
    if self_delimited {
        let bytes = parse_size(data, len, &mut size[count as usize - 1]);
        len -= bytes;
        if size[count as usize - 1] < 0 || size[(count - 1) as usize] as i32 > len {
            return Error::InvalidPacket as i32;
        }
        data = &data[bytes as usize..];
        offset += bytes as usize;

        // For CBR packets, apply the size to all the frames.
        if is_cbr {
            if size[(count - 1) as usize] as i32 * count > len {
                return Error::InvalidPacket as i32;
            }
            for i in 0..count - 1 {
                size[i as usize] = size[(count - 1) as usize];
            }
        } else if bytes + size[(count - 1) as usize] as i32 > last_size {
            return Error::InvalidPacket as i32;
        }
    } else {
        // Because it's not encoded explicitly, it's possible the size of the
        // last packet (or all the packets, for the CBR case) is larger than
        // 1275. Reject them here.
        if last_size > 1275 {
            return Error::InvalidPacket as i32;
        }
        size[(count - 1) as usize] = last_size as i16;
    }
    if let Some(payload_offset) = payload_offset {
        *payload_offset = offset as i32;
    }

    // Store the offsets to the individual frames in `self.frames`
    for i in 0..count as usize {
        if let Some(ref mut frames) = frames {
            frames[i] = offset;
        }
        let size = size[i] as usize;
        if size > data.len() {
            return Error::InvalidPacket as i32;
        }
        data = &data[size..];
        offset += size;
    }

    if let Some(packet_offset) = packet_offset {
        *packet_offset = pad + offset as i32;
    }
    if let Some(out_toc) = out_toc {
        *out_toc = toc;
    }
    if let Some(padding_out) = padding_out.as_mut() {
        **padding_out = pad;
    }

    count
}

/// A single frame within a parsed Opus packet.
#[derive(Debug, Clone)]
pub struct PacketFrame {
    /// Byte offset of this frame within the original packet data.
    pub offset: usize,
    /// Size of this frame in bytes.
    pub size: usize,
}

/// Result of parsing an Opus packet with [`opus_packet_parse`].
#[derive(Debug, Clone)]
pub struct ParsedPacket {
    /// Table-of-contents byte from the packet header.
    pub toc: u8,
    /// Per-frame offset and size information.
    pub frames: Vec<PacketFrame>,
    /// Byte offset of the payload (first frame data) within the packet.
    pub payload_offset: usize,
}

/// Parse an opus packet into one or more frames.
///
/// Opus_decode will perform this operation internally so most applications do
/// not need to use this function.
///
/// Returns a [`ParsedPacket`] with the TOC byte, per-frame offsets/sizes,
/// and the payload offset within the packet.
///
/// Upstream C: include/opus.h:opus_packet_parse
pub fn opus_packet_parse(data: &[u8]) -> Result<ParsedPacket, Error> {
    let mut toc: u8 = 0;
    let mut frame_offsets = [0usize; 48];
    let mut size = [0i16; 48];
    let mut payload_offset: i32 = 0;

    let count = opus_packet_parse_impl(
        data,
        false,
        Some(&mut toc),
        Some(&mut frame_offsets[..]),
        &mut size,
        Some(&mut payload_offset),
        None,
        None,
    );
    if count < 0 {
        return Err(Error::from_code(count));
    }
    let frames = (0..count as usize)
        .map(|i| PacketFrame {
            offset: frame_offsets[i],
            size: size[i] as usize,
        })
        .collect();
    Ok(ParsedPacket {
        toc,
        frames,
        payload_offset: payload_offset as usize,
    })
}
