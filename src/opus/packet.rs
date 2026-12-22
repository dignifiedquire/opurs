//! Opus packet parsing and signal processing utilities.
//!
//! Upstream C: `src/opus.c`

use std::fmt;

use crate::{
    arch::Arch,
    enums::{Bandwidth, Channels, Mode, SampleRate},
    error::{Error, Result},
};

/// The most frames a packet holds: 120 ms of 2.5 ms frames.
const MAX_FRAMES: usize = 48;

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

    let pcm = &mut pcm[..frame_size * channels];
    // The maximum of the samples would let a NaN sample hide a peak.
    let has_peaks = pcm
        .chunks(64)
        .any(|chunk| chunk.iter().fold(false, |found, x| found | (x.abs() > 1.)));
    if has_peaks {
        // First thing: saturate everything to +/- 2 which is the highest level our
        // non-linearity can handle. At the point where the signal reaches +/-2,
        // the derivative will be zero anyway, so this doesn't introduce any
        // discontinuity in the derivative.
        // Upstream's FMAX and FMIN are comparisons that keep a NaN sample. `f32::max` and
        // `f32::min` would replace it with a bound.
        for sample in pcm.iter_mut() {
            let floored = if -2.0f32 > *sample { -2.0 } else { *sample };
            *sample = if 2.0f32 < floored { 2.0 } else { floored };
        }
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
        if !has_peaks {
            softclip_mem[c] = 0.;
            continue;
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

/// A smooth limiter keeping interleaved float PCM within `[-1, 1]`.
///
/// Each channel's curve carries over from one [`SoftClip::apply`] call to the next, so
/// consecutive frames join without a discontinuity.
#[derive(Clone, Debug)]
pub struct SoftClip {
    // The clipping coefficient of each channel at the end of the last frame, C's `softclip_mem`.
    mem: Vec<f32>,
}

impl SoftClip {
    /// Creates a soft clipper for PCM of `channels` interleaved channels.
    #[must_use]
    pub fn new(channels: usize) -> Self {
        Self {
            mem: vec![0.0; channels],
        }
    }

    /// Clips the whole frames in `pcm` in place, leaving any trailing partial frame unchanged.
    ///
    /// Upstream C: include/opus.h:opus_pcm_soft_clip
    pub fn apply(&mut self, pcm: &mut [f32]) {
        let channels = self.mem.len();
        let frame_size = pcm.len().checked_div(channels).unwrap_or(0);
        opus_pcm_soft_clip_impl(pcm, frame_size, channels, &mut self.mem, Arch::default());
    }
}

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
pub(crate) fn opus_packet_get_samples_per_frame(data: u8, fs: i32) -> i32 {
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
#[derive(Clone)]
pub struct Packet<'a> {
    toc: u8,
    frames: [&'a [u8]; MAX_FRAMES],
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
        let count = opus_packet_parse_impl(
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
            toc,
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
        opus_packet_get_bandwidth(self.toc)
    }

    /// Returns the channel count of the packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
    #[must_use]
    pub fn channels(&self) -> Channels {
        opus_packet_get_nb_channels(self.toc)
    }

    /// Returns the codec mode of the packet.
    ///
    /// Upstream C: src/opus_decoder.c:opus_packet_get_mode
    #[must_use]
    pub fn mode(&self) -> Mode {
        opus_packet_get_mode(self.toc)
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
        usize::try_from(opus_packet_get_samples_per_frame(self.toc, i32::from(rate)))
            .unwrap_or_default()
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
        let silk_frames = (opus_packet_get_samples_per_frame(self.toc, 48_000) / 960).max(1);
        let mut lbrr = first >> (7 - silk_frames) & 0x1;
        if self.channels() == Channels::Stereo {
            lbrr |= first >> (6 - 2 * silk_frames) & 0x1;
        }
        lbrr != 0
    }
}

impl fmt::Debug for Packet<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Packet")
            .field("toc", &self.toc)
            .field("frames", &self.frames.get(..self.count).unwrap_or_default())
            .field("padding", &self.padding)
            .finish()
    }
}

/// Returns the audio bandwidth the TOC byte `toc` signals.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
pub(crate) fn opus_packet_get_bandwidth(toc: u8) -> Bandwidth {
    if toc & 0x80 != 0 {
        match toc >> 5 & 0x3 {
            0 => Bandwidth::Narrowband,
            1 => Bandwidth::Wideband,
            2 => Bandwidth::Superwideband,
            _ => Bandwidth::Fullband,
        }
    } else if toc & 0x60 == 0x60 {
        if toc & 0x10 != 0 {
            Bandwidth::Fullband
        } else {
            Bandwidth::Superwideband
        }
    } else {
        match toc >> 5 & 0x3 {
            0 => Bandwidth::Narrowband,
            1 => Bandwidth::Mediumband,
            _ => Bandwidth::Wideband,
        }
    }
}

/// Returns the channel count the TOC byte `toc` signals.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
pub(crate) fn opus_packet_get_nb_channels(toc: u8) -> Channels {
    if toc & 0x4 != 0 {
        Channels::Stereo
    } else {
        Channels::Mono
    }
}

/// Returns the codec mode the TOC byte `toc` signals.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_mode
pub(crate) fn opus_packet_get_mode(toc: u8) -> Mode {
    if toc & 0x80 != 0 {
        Mode::CeltOnly
    } else if toc & 0x60 == 0x60 {
        Mode::Hybrid
    } else {
        Mode::SilkOnly
    }
}

/// Returns the frame count the first two bytes of `packet` signal, or a negative `OPUS_*` code.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_frames
pub(crate) fn opus_packet_get_nb_frames(packet: &[u8]) -> i32 {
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
        (packet[1] & 0x3f) as i32
    }
}

/// Returns the samples per channel `packet` decodes to at `fs` Hz, or a negative `OPUS_*` code.
///
/// Reads only the first two bytes, and rejects packets longer than 120 ms.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
pub(crate) fn opus_packet_get_nb_samples_raw(packet: &[u8], fs: i32) -> i32 {
    let count: i32 = opus_packet_get_nb_frames(packet);
    if count < 0 {
        return count;
    }
    let samples = count * opus_packet_get_samples_per_frame(packet[0], fs);
    if samples * 25 > fs * 3 {
        Error::InvalidPacket as i32
    } else {
        samples
    }
}

/// Returns the samples per channel `packet` decodes to at `fs` Hz.
///
/// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
pub(crate) fn opus_packet_get_nb_samples(packet: &[u8], fs: i32) -> Result<usize> {
    let ret = opus_packet_get_nb_samples_raw(packet, fs);
    if ret < 0 {
        Err(Error::from_code(ret))
    } else {
        Ok(ret as usize)
    }
}
