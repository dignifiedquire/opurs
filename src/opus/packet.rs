//! Opus packet parsing.
//!
//! Upstream C: `src/opus.c`
//! Upstream C: `src/opus_decoder.c`

use crate::{
    enums::{Bandwidth, Channels, Mode, SampleRate},
    error::{Error, Result},
};

/// The most frames a packet holds: 120 ms of 2.5 ms frames.
///
/// Upstream C: src/opus_private.h:OpusRepacketizer
pub(crate) const MAX_FRAMES: usize = 48;

/// Encode a frame size in Opus variable-length size format.
///
/// Uses the same 1-byte / 2-byte encoding rules as upstream packet parsing.
///
/// Upstream C: src/opus.c:encode_size
pub(crate) fn encode_size(size: i32, data: &mut [u8]) -> usize {
    if size < 252 {
        data[0] = size as u8;
        1
    } else {
        data[0] = (252 + (size & 0x3)) as u8;
        data[1] = ((size - i32::from(data[0])) >> 2) as u8;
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
        *size = data[0].into();
        1
    } else if len < 2 {
        *size = -1;
        -1
    } else {
        *size = 4 * i16::from(data[1]) + i16::from(data[0]);
        2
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
pub fn parse_frames(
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

    let framesize = Toc(data[0]).samples_per_frame(48000);

    // the table of content byte
    let toc = data[0];

    let mut data = &data[1..];
    let mut len = len - 1;
    let mut offset = 1;
    let mut last_size = len;

    match i32::from(toc) & 0x3 {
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
            if size[0] < 0 || i32::from(size[0]) > len {
                return Error::InvalidPacket as i32;
            }
            data = &data[bytes as usize..];
            offset += bytes as usize;
            last_size = len - i32::from(size[0]);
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
            count = i32::from(ch) & 0x3f;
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
                    let p = data[0].into();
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
            is_cbr = i32::from(ch) & 0x80 == 0;
            if !is_cbr {
                // VBR case
                last_size = len;
                for i in 0..count - 1 {
                    let bytes = parse_size(data, len, &mut size[i as usize]);
                    len -= bytes;
                    if i32::from(size[i as usize]) < 0 || i32::from(size[i as usize]) > len {
                        return Error::InvalidPacket as i32;
                    }
                    data = &data[bytes as usize..];
                    offset += bytes as usize;
                    last_size -= bytes + i32::from(size[i as usize]);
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
        if size[count as usize - 1] < 0 || i32::from(size[(count - 1) as usize]) > len {
            return Error::InvalidPacket as i32;
        }
        data = &data[bytes as usize..];
        offset += bytes as usize;

        // For CBR packets, apply the size to all the frames.
        if is_cbr {
            if i32::from(size[(count - 1) as usize]) * count > len {
                return Error::InvalidPacket as i32;
            }
            for i in 0..count - 1 {
                size[i as usize] = size[(count - 1) as usize];
            }
        } else if bytes + i32::from(size[(count - 1) as usize]) > last_size {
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

/// A single unit of transmitted Opus data, parsed into frames and padding borrowed from its bytes.
///
/// # Examples
///
/// ```
/// use opurs::{Application, Channels, Encoder, Mode, SampleRate, packet::Packet};
///
/// let rate = SampleRate::Hz48000;
/// let mut encoder = Encoder::new(rate, Channels::Mono, Application::RestrictedLowDelay)?;
/// let mut data = [0u8; 1500];
/// let len = encoder.encode(&[0i16; 960], &mut data)?;
///
/// let packet = Packet::parse(&data[..len])?;
/// assert_eq!(packet.mode(), Mode::CeltOnly);
/// assert_eq!(packet.channels(), Channels::Mono);
/// assert_eq!(packet.frames().len(), 1);
/// assert_eq!(packet.samples(rate), 960);
/// # Ok::<(), opurs::Error>(())
/// ```
#[derive(Clone, derive_more::Debug)]
pub struct Packet<'a> {
    #[debug("{:?}", toc.0)]
    toc: Toc,
    #[debug("{:?}", frames.get(..*count).unwrap_or_default())]
    frames: [&'a [u8]; MAX_FRAMES],
    #[debug(skip)]
    count: usize,
    padding: &'a [u8],
}

impl<'a> Packet<'a> {
    /// Parses `data` as a single Opus packet, laid out as RFC 6716 section 3 describes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if `data` is not a valid packet.
    ///
    /// Upstream C: include/opus.h:opus_packet_parse
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let mut toc = 0;
        let mut offsets = [0; MAX_FRAMES];
        let mut sizes = [0; MAX_FRAMES];
        let mut packet_offset = 0;
        let mut padding_len = 0;
        let count = parse_frames(
            data,
            false,
            Some(&mut toc),
            Some(&mut offsets),
            &mut sizes,
            None,
            Some(&mut packet_offset),
            Some(&mut padding_len),
        );
        let count = usize::try_from(count).map_err(|_| Error::from_code(count))?;
        let mut frames: [&[u8]; MAX_FRAMES] = [&[]; MAX_FRAMES];
        for ((frame, &offset), &size) in frames.iter_mut().zip(&offsets).zip(&sizes).take(count) {
            let size = usize::try_from(size).map_err(|_| Error::InvalidPacket)?;
            *frame = data
                .get(offset..offset + size)
                .ok_or(Error::InvalidPacket)?;
        }
        let end = usize::try_from(packet_offset).map_err(|_| Error::InvalidPacket)?;
        let len = usize::try_from(padding_len).map_err(|_| Error::InvalidPacket)?;
        let padding = end
            .checked_sub(len)
            .and_then(|start| data.get(start..end))
            .ok_or(Error::InvalidPacket)?;
        Ok(Packet {
            toc: Toc(toc),
            frames,
            count,
            padding,
        })
    }

    /// Returns the audio bandwidth of the packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.toc.bandwidth()
    }

    /// Returns the channel count of the packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.toc.channels()
    }

    /// Returns the codec mode of the packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_mode
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.toc.mode()
    }

    /// Returns the frames of the packet, in order.
    pub fn frames(&self) -> impl ExactSizeIterator<Item = &'a [u8]> {
        self.frames.iter().take(self.count).copied()
    }

    /// Returns the samples per channel in each frame at `rate`.
    ///
    /// Upstream C: include/opus.h:opus_packet_get_samples_per_frame
    #[must_use]
    pub fn samples_per_frame(&self, rate: SampleRate) -> usize {
        usize::try_from(self.toc.samples_per_frame(i32::from(rate))).unwrap_or_default()
    }

    /// Returns the samples per channel in the packet at `rate`.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
    #[must_use]
    pub fn samples(&self, rate: SampleRate) -> usize {
        self.count * self.samples_per_frame(rate)
    }

    /// Returns the padding after the last frame.
    #[must_use]
    pub fn padding(&self) -> &'a [u8] {
        self.padding
    }

    /// Returns whether the first frame carries SILK in-band FEC (LBRR) data.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_has_lbrr
    #[must_use]
    pub fn has_lbrr(&self) -> bool {
        if self.mode() == Mode::CeltOnly {
            return false;
        }
        let Some(&first) = self.frames[0].first() else {
            return false;
        };
        // The LBRR flags follow one VAD flag per 20 ms SILK frame.
        let silk_frames = (self.toc.samples_per_frame(48_000) / 960).max(1);
        let mut lbrr = first >> (7 - silk_frames) & 0x1;
        if self.channels() == Channels::Stereo {
            lbrr |= first >> (6 - 2 * silk_frames) & 0x1;
        }
        lbrr != 0
    }
}

/// Returns the frame count the first two bytes of `packet` signal, or a negative `OPUS_*` code.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_frames
#[must_use]
pub(crate) fn count_frames(packet: &[u8]) -> i32 {
    if packet.is_empty() {
        return Error::BadArg as i32;
    }
    let count = packet[0] & 0x3;
    if count == 0 {
        1
    } else if count != 3 {
        2
    } else if packet.len() < 2 {
        Error::InvalidPacket as i32
    } else {
        i32::from(packet[1] & 0x3f)
    }
}

/// Returns the samples per channel `packet` decodes to at `fs` Hz, or a negative `OPUS_*` code.
///
/// Reads only the first two bytes, and rejects packets longer than 120 ms.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
#[must_use]
pub(crate) fn count_samples(packet: &[u8], fs: i32) -> i32 {
    let count: i32 = count_frames(packet);
    if count < 0 {
        return count;
    }
    let samples = count * Toc(packet[0]).samples_per_frame(fs);
    if samples * 25 > fs * 3 {
        Error::InvalidPacket as i32
    } else {
        samples
    }
}

/// The first byte of a packet, which holds its mode, bandwidth, frame duration and channels.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Toc(pub(crate) u8);

impl Toc {
    /// Upstream C: src/opus_encoder.c:gen_toc
    #[must_use]
    pub(crate) fn new(
        mode: Mode,
        mut framerate: i32,
        bandwidth: Bandwidth,
        channels: Channels,
    ) -> Self {
        let mut period: i32 = 0;
        let mut toc: u8;
        while framerate < 400 {
            framerate <<= 1;
            period += 1;
        }
        if mode == Mode::SilkOnly {
            toc = ((bandwidth as i32 - Bandwidth::Narrowband as i32) << 5) as u8;
            toc = (i32::from(toc) | (period - 2) << 3) as u8;
        } else if mode == Mode::CeltOnly {
            let mut tmp: i32 = bandwidth as i32 - Bandwidth::Mediumband as i32;
            if tmp < 0 {
                tmp = 0;
            }
            toc = 0x80;
            toc = (i32::from(toc) | tmp << 5) as u8;
            toc = (i32::from(toc) | period << 3) as u8;
        } else {
            toc = 0x60;
            toc =
                (i32::from(toc) | (bandwidth as i32 - Bandwidth::Superwideband as i32) << 4) as u8;
            toc = (i32::from(toc) | (period - 2) << 3) as u8;
        }
        toc = (i32::from(toc) | i32::from(channels == Channels::Stereo) << 2) as u8;
        Self(toc)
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
    #[must_use]
    pub(crate) fn samples_per_frame(self, fs: i32) -> i32 {
        if self.0 & 0x80 != 0 {
            let audiosize = i32::from(self.0) >> 3 & 0x3;
            (fs << audiosize) / 400
        } else if i32::from(self.0) & 0x60 == 0x60 {
            if i32::from(self.0) & 0x8 != 0 {
                fs / 50
            } else {
                fs / 100
            }
        } else {
            let audiosize = i32::from(self.0) >> 3 & 0x3;
            if audiosize == 3 {
                fs * 60 / 1000
            } else {
                (fs << audiosize) / 100
            }
        }
    }

    /// Returns the audio bandwidth the TOC byte `toc` signals.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
    #[must_use]
    pub(crate) fn bandwidth(self) -> Bandwidth {
        if self.0 & 0x80 != 0 {
            match self.0 >> 5 & 0x3 {
                0 => Bandwidth::Narrowband,
                1 => Bandwidth::Wideband,
                2 => Bandwidth::Superwideband,
                _ => Bandwidth::Fullband,
            }
        } else if self.0 & 0x60 == 0x60 {
            if self.0 & 0x10 != 0 {
                Bandwidth::Fullband
            } else {
                Bandwidth::Superwideband
            }
        } else {
            match self.0 >> 5 & 0x3 {
                0 => Bandwidth::Narrowband,
                1 => Bandwidth::Mediumband,
                _ => Bandwidth::Wideband,
            }
        }
    }

    /// Returns the channel count the TOC byte `toc` signals.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
    #[must_use]
    pub(crate) fn channels(self) -> Channels {
        if self.0 & 0x4 != 0 {
            Channels::Stereo
        } else {
            Channels::Mono
        }
    }

    /// Returns the codec mode the TOC byte `toc` signals.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_mode
    #[must_use]
    pub(crate) fn mode(self) -> Mode {
        if self.0 & 0x80 != 0 {
            Mode::CeltOnly
        } else if self.0 & 0x60 == 0x60 {
            Mode::Hybrid
        } else {
            Mode::SilkOnly
        }
    }
}
