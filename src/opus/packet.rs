//! Opus packet parsing.
// Upstream C: `src/opus.c`
// Upstream C: `src/opus_decoder.c`

use core::{iter, ops::Range};

use crate::{
    enums::{Bandwidth, Channels, Mode, SampleRate},
    error::{Error, Result},
    opus::{
        extensions::{Extension, ExtensionIterator},
        multistream::decoder::validate_packet,
    },
};

/// The most frames a packet holds: 120 ms of 2.5 ms frames.
// Upstream C: src/opus_private.h:OpusRepacketizer
pub(crate) const MAX_FRAMES: usize = 48;

/// Writes a frame size of at most 1275 to `data`, and returns the 1 or 2 bytes it takes.
// Upstream C: src/opus.c:encode_size
pub(crate) fn encode_size(size: usize, data: &mut [u8]) -> usize {
    if size < 252 {
        data[0] = size as u8;
        1
    } else {
        data[0] = (252 + (size & 0x3)) as u8;
        data[1] = ((size - usize::from(data[0])) >> 2) as u8;
        2
    }
}

/// Splits a frame size field off the front of `data`, or returns `None` if it is cut short.
// Upstream C: src/opus.c:parse_size
fn split_off_size(data: &mut &[u8]) -> Option<usize> {
    let first = usize::from(*data.split_off_first()?);
    if first < 252 {
        return Some(first);
    }
    let second = usize::from(*data.split_off_first()?);
    Some(4 * second + first)
}

/// Whether a packet codes the size of its last frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Framing {
    /// The size of the last frame is not coded, it takes the rest up to the padding.
    Standard,
    /// Self-delimited framing has an extra size for the last frame.
    ///
    /// Every stream of a multistream packet but the last uses it.
    SelfDelimited,
}

/// The most bytes in a single frame.
const MAX_FRAME_LEN: usize = 1275;

/// The positions of the frames and the padding in the bytes of a packet.
#[derive(Clone, Copy, Debug)]
pub struct FrameLayout {
    count: usize,
    // Every size is at most `MAX_FRAME_LEN`, and a larger type makes parsing slower.
    sizes: [u16; MAX_FRAMES],
    /// The start of the first frame.
    start: usize,
    /// The end of the last frame, where the padding starts.
    end: usize,
    padding_len: usize,
}

impl FrameLayout {
    /// Returns the number of frames.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns the range of each frame, in order.
    pub fn frames(&self) -> impl Iterator<Item = Range<usize>> {
        let mut end = self.start;
        self.sizes.iter().take(self.count).map(move |&size| {
            let start = end;
            end += usize::from(size);
            start..end
        })
    }

    /// Returns the range of the padding.
    #[must_use]
    pub fn padding(&self) -> Range<usize> {
        self.end..self.packet_len()
    }

    /// Returns the length of the packet, with its padding.
    #[must_use]
    pub fn packet_len(&self) -> usize {
        self.end + self.padding_len
    }
}

/// Finds the frames of the packet at the start of `data`, laid out as RFC 6716 section 3
/// describes.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if `data` does not start with a valid packet.
// Upstream C: src/opus.c:opus_packet_parse_impl
pub fn parse_frames(data: &[u8], framing: Framing) -> Result<FrameLayout> {
    let mut rest = data;
    let toc = *rest.split_off_first().ok_or(Error::InvalidPacket)?;
    let mut padding_len = 0;
    // Frames of a CBR packet have the same size.
    let (count, is_cbr) = match toc & 0x3 {
        0 => (1, false),
        1 => (2, true),
        2 => (2, false),
        _ => {
            // The frame count is in bits 0 to 5, the padding flag in bit 6 and the VBR flag in
            // bit 7.
            let header = *rest.split_off_first().ok_or(Error::InvalidPacket)?;
            let count = usize::from(header & 0x3f);
            if count == 0 || Toc(toc).samples_per_frame(48_000) * count > 5760 {
                return Err(Error::InvalidPacket);
            }
            if header & 0x40 != 0 {
                loop {
                    let bytes = *rest.split_off_first().ok_or(Error::InvalidPacket)?;
                    padding_len += usize::from(bytes.min(254));
                    // The sum of a long packet can overflow `usize` on 32-bit targets, so every
                    // step compares it.
                    if padding_len > rest.len() {
                        return Err(Error::InvalidPacket);
                    }
                    // Any padding length below 255 is the last one.
                    if bytes < 255 {
                        break;
                    }
                }
            }
            (count, header & 0x80 == 0)
        }
    };
    let mut rest = &rest[..rest.len() - padding_len];

    let mut sizes = [0; MAX_FRAMES];
    let mut coded_len = 0;
    if !is_cbr {
        for size in &mut sizes[..count - 1] {
            let len = split_off_size(&mut rest).ok_or(Error::InvalidPacket)?;
            *size = len as u16;
            coded_len += len;
        }
    }
    let last = match framing {
        Framing::SelfDelimited => split_off_size(&mut rest),
        Framing::Standard if is_cbr => {
            let is_divisible = rest.len().is_multiple_of(count);
            is_divisible.then(|| rest.len() / count)
        }
        Framing::Standard => rest.len().checked_sub(coded_len),
    }
    .ok_or(Error::InvalidPacket)?;
    let frames_len = if is_cbr {
        last * count
    } else {
        coded_len + last
    };
    // The standard framing does not code the size of the last frame, so it can exceed the limit.
    if last > MAX_FRAME_LEN || frames_len > rest.len() {
        return Err(Error::InvalidPacket);
    }
    if is_cbr {
        sizes[..count].fill(last as u16);
    } else {
        sizes[count - 1] = last as u16;
    }
    let start = data.len() - padding_len - rest.len();
    Ok(FrameLayout {
        count,
        sizes,
        start,
        end: start + frames_len,
        padding_len,
    })
}

/// An Opus packet, parsed into one or more frames.
///
/// [`Decoder`](crate::Decoder) will perform this operation internally so most
/// applications do not need to use this type. The packet does not copy the frames,
/// they are slices of the input packet.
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
    /// The bytes of the packet, with its padding.
    #[debug(skip)]
    pub(crate) data: &'a [u8],
    #[debug(skip)]
    pub(crate) framing: Framing,
}

impl<'a> Packet<'a> {
    /// Parses an Opus packet into one or more frames.
    ///
    /// - `data`: Opus packet to be parsed. It has to end with the packet, because the
    ///   last frame has no coded length.
    ///
    /// A multistream packet with more than one stream has another layout, and
    /// [`count_samples`] returns its duration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if `data` is corrupted or of an unsupported
    /// type.
    // Upstream C: include/opus.h:opus_packet_parse
    #[doc(alias = "opus_packet_parse")]
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::parse_framed(data, Framing::Standard)
    }

    /// Parses the packet at the start of `data`.
    // Upstream C: src/opus.c:opus_packet_parse_impl
    fn parse_framed(data: &'a [u8], framing: Framing) -> Result<Self> {
        let layout = parse_frames(data, framing)?;
        let mut frames: [&[u8]; MAX_FRAMES] = [&[]; MAX_FRAMES];
        for (frame, range) in frames.iter_mut().zip(layout.frames()) {
            *frame = &data[range];
        }
        Ok(Packet {
            toc: Toc(data[0]),
            frames,
            count: layout.count(),
            padding: &data[layout.padding()],
            data: &data[..layout.packet_len()],
            framing,
        })
    }

    /// Returns the bandwidth of the packet.
    ///
    /// The encoder can change it from packet to packet.
    // Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
    #[doc(alias = "opus_packet_get_bandwidth")]
    #[must_use]
    pub fn bandwidth(&self) -> Bandwidth {
        self.toc.bandwidth()
    }

    /// Returns the number of channels of the packet.
    ///
    /// A stereo encoder can code single packets in mono, and a decoder converts
    /// both to its own channel count.
    // Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
    #[doc(alias = "opus_packet_get_nb_channels")]
    #[must_use]
    pub fn channels(&self) -> Channels {
        self.toc.channels()
    }

    /// Returns the codec mode of the packet.
    // Upstream C: src/opus_decoder.c:opus_packet_get_mode
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.toc.mode()
    }

    /// Returns the encapsulated frames, in order.
    ///
    /// Their number is the number of frames in the packet, from 1 to 48. All frames
    /// have the same duration. A frame of at most 1 byte holds no audio, and a decoder
    /// conceals it.
    #[doc(alias = "opus_packet_get_nb_frames")]
    pub fn frames(&self) -> impl ExactSizeIterator<Item = &'a [u8]> {
        self.frames.iter().take(self.count).copied()
    }

    /// Returns the number of samples per frame.
    ///
    /// The samples are counted for each channel, at the sampling rate `rate`.
    // Upstream C: include/opus.h:opus_packet_get_samples_per_frame
    #[doc(alias = "opus_packet_get_samples_per_frame")]
    #[must_use]
    pub fn samples_per_frame(&self, rate: SampleRate) -> usize {
        self.toc.samples_per_frame(rate as u32)
    }

    /// Returns the number of samples of the packet.
    ///
    /// The samples are counted for each channel, at the sampling rate `rate`. This is
    /// usually the rate of the decoder, because packets do not carry the rate of their
    /// encoder. The duration is at most 120 ms.
    // Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
    #[doc(alias = "opus_packet_get_nb_samples")]
    #[must_use]
    pub fn samples(&self, rate: SampleRate) -> usize {
        self.count * self.samples_per_frame(rate)
    }

    /// Returns the padding after the last frame.
    ///
    /// It can hold extensions, such as DRED and the quality extension.
    #[must_use]
    pub fn padding(&self) -> &'a [u8] {
        self.padding
    }

    /// Returns the extensions in the padding, in bitstream order.
    ///
    /// This excludes real padding, separators, and repeat indicators, but includes the
    /// repeated extensions. Due to the extension repetition mechanism, extensions are
    /// not necessarily returned in frame order. Those of the same frame are always in
    /// their order. A stable sort by [`Extension::frame`] therefore gives the frame order.
    ///
    /// The repeat mechanism can represent up to 48 extensions with a single input byte,
    /// so a list of all extensions can take much more memory than the packet.
    ///
    /// # Errors
    ///
    /// After the extensions before a malformed one, the iterator returns
    /// [`Error::InvalidPacket`] and ends. The frames of such a packet are still valid.
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{Error, packet::Packet};
    ///
    /// /// Returns the number of bytes DRED takes in a packet.
    /// fn dred_len(packet: &[u8]) -> Result<usize, Error> {
    ///     let mut len = 0;
    ///     for extension in Packet::parse(packet)?.extensions() {
    ///         let extension = extension?;
    ///         if extension.id() == 126 {
    ///             len += extension.data().len();
    ///         }
    ///     }
    ///     Ok(len)
    /// }
    /// # // A frame without data, and 5 bytes of padding with an extension.
    /// # assert_eq!(dred_len(&[0xf8 | 3, 0x41, 5, 126 << 1, b'D', 12, 0, 0]), Ok(4));
    /// # assert_eq!(dred_len(&[0xf8]), Ok(0));
    /// ```
    // Upstream C: src/extensions.c:opus_packet_extensions_parse
    pub fn extensions(&self) -> impl Iterator<Item = Result<Extension<'a>>> + use<'a> {
        let mut extensions = Some(ExtensionIterator::new(self.padding, self.count));
        iter::from_fn(move || {
            let next = extensions.as_mut()?.next().transpose();
            if !matches!(next, Some(Ok(_))) {
                extensions = None;
            }
            next.map(|extension| extension.map(Extension))
        })
    }

    /// Returns whether the packet has LBRR, the in-band forward error correction data.
    ///
    /// [`Input::Fec`](crate::Input::Fec) then recovers the end of the packet before
    /// this one. Without the data, it only conceals the loss.
    // Upstream C: src/opus_decoder.c:opus_packet_has_lbrr
    #[doc(alias = "opus_packet_has_lbrr")]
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

/// Splits a given Opus multistream packet into the packets of its streams.
///
/// - `packet`: Opus multistream packet to be split. It has to end with the packet,
///   because the last frame has no coded length.
/// - `streams`: The number of streams (not channels) in the packet. This must be at
///   least 1. [`Layout::streams`](crate::multistream::Layout::streams) returns it. A
///   wrong number often gives no error.
///
/// The iterator returns the packets in the order of the streams, with all coupled
/// streams at the beginning. It does not allocate memory.
///
/// Every packet but the last uses the self-delimited framing described in Appendix B
/// of [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716). A
/// [`Decoder`](crate::Decoder) needs a normal Opus packet:
/// [`Repacketizer::push_packet`](crate::packet::Repacketizer::push_packet) takes the
/// packet of a stream, and
/// [`Repacketizer::emit`](crate::packet::Repacketizer::emit) writes a normal one.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `streams` is 0, and [`Error::InvalidPacket`] if
/// `packet` did not contain a valid multistream packet: a stream is malformed or
/// missing, or the streams have different durations.
///
/// # Examples
///
/// This lists the streams of 5.1 surround sound:
///
/// ```
/// use opurs::{
///     Application, SampleRate,
///     multistream::{Encoder, MappingFamily},
///     packet::split_multistream,
/// };
///
/// let (rate, family) = (SampleRate::Hz48000, MappingFamily::Vorbis);
/// let mut encoder = Encoder::surround(rate, 6, family, Application::Audio)?;
/// let mut packet = [0u8; 8000];
/// let len = encoder.encode(&[0i16; 6 * 960], &mut packet)?;
///
/// let streams = usize::from(encoder.layout().streams());
/// let packets = split_multistream(&packet[..len], streams)?;
/// for (stream, packet) in packets.enumerate() {
///     let bytes: usize = packet.frames().map(<[u8]>::len).sum();
///     println!("Stream {stream}: {:?}, {bytes} bytes", packet.bandwidth());
///     assert_eq!(packet.samples(rate), 960);
/// }
/// # assert_eq!(split_multistream(&packet[..len], streams)?.count(), 4);
/// # Ok::<(), opurs::Error>(())
/// ```
// Upstream C: src/opus_multistream_decoder.c:opus_multistream_decode_native
pub fn split_multistream(
    packet: &[u8],
    streams: usize,
) -> Result<impl Iterator<Item = Packet<'_>>> {
    if streams == 0 {
        return Err(Error::BadArg);
    }
    validate_packet(packet, streams, SampleRate::Hz48000)?;
    let mut rest = packet;
    let packets = (1..=streams).map_while(move |stream| {
        let framing = if stream == streams {
            Framing::Standard
        } else {
            Framing::SelfDelimited
        };
        // `validate_packet` has parsed every stream, so this does not fail.
        let packet = Packet::parse_framed(rest, framing).ok()?;
        rest = &rest[packet.data.len()..];
        Some(packet)
    });
    Ok(packets)
}

/// Returns the number of frames in an Opus packet, as its first two bytes signal it.
// Upstream C: src/opus_decoder.c:opus_packet_get_nb_frames
pub(crate) fn count_frames(packet: &[u8]) -> Result<usize> {
    if packet.is_empty() {
        return Err(Error::BadArg);
    }
    let count = packet[0] & 0x3;
    if count == 0 {
        Ok(1)
    } else if count != 3 {
        Ok(2)
    } else if packet.len() < 2 {
        Err(Error::InvalidPacket)
    } else {
        Ok(usize::from(packet[1] & 0x3f))
    }
}

/// Returns the number of samples of an Opus packet.
///
/// The samples are counted for each channel, at the sampling rate `rate`. `packet`
/// can also be a multistream packet, because all its streams have the same
/// duration. Only the first two bytes are read, so the rest can be invalid. A packet
/// with a frame count of 0 has 0 samples, and a decoder rejects it.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `packet` is empty, and [`Error::InvalidPacket`] if
/// the frame count is missing or the duration exceeds 120 ms.
// Upstream C: src/opus_decoder.c:opus_packet_get_nb_samples
#[doc(alias = "opus_packet_get_nb_samples")]
#[doc(alias = "opus_decoder_get_nb_samples")]
pub fn count_samples(packet: &[u8], rate: SampleRate) -> Result<usize> {
    let count = count_frames(packet)?;
    let rate = rate as u32;
    let samples = count * Toc(packet[0]).samples_per_frame(rate);
    if samples * 25 > rate as usize * 3 {
        Err(Error::InvalidPacket)
    } else {
        Ok(samples)
    }
}

/// The first byte of a packet, which holds its mode, bandwidth, frame duration and channels.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Toc(pub(crate) u8);

impl Toc {
    /// Encodes the mode, bandwidth, frame duration and channels of a packet.
    // Upstream C: src/opus_encoder.c:gen_toc
    #[must_use]
    pub(crate) fn new(
        mode: Mode,
        mut framerate: u32,
        bandwidth: Bandwidth,
        channels: Channels,
    ) -> Self {
        let mut period: u32 = 0;
        while framerate < 400 {
            framerate <<= 1;
            period += 1;
        }
        let above = |lowest: Bandwidth| (bandwidth as u32).saturating_sub(lowest as u32);
        let toc = match mode {
            Mode::SilkOnly => above(Bandwidth::Narrowband) << 5 | (period - 2) << 3,
            Mode::CeltOnly => 0x80 | above(Bandwidth::Mediumband) << 5 | period << 3,
            Mode::Hybrid => 0x60 | above(Bandwidth::Superwideband) << 4 | (period - 2) << 3,
        };
        Self((toc | u32::from(channels == Channels::Stereo) << 2) as u8)
    }

    /// Returns the number of samples per frame, for each channel.
    ///
    /// `fs` is the sampling rate in Hz. This must be a multiple of 400, or
    /// inaccurate results will be returned.
    // Upstream C: include/opus.h:opus_packet_get_samples_per_frame
    #[must_use]
    pub(crate) fn samples_per_frame(self, fs: u32) -> usize {
        let fs = fs as usize;
        if self.0 & 0x80 != 0 {
            let audiosize = self.0 >> 3 & 0x3;
            (fs << audiosize) / 400
        } else if self.0 & 0x60 == 0x60 {
            if self.0 & 0x8 != 0 { fs / 50 } else { fs / 100 }
        } else {
            let audiosize = self.0 >> 3 & 0x3;
            if audiosize == 3 {
                fs * 60 / 1000
            } else {
                (fs << audiosize) / 100
            }
        }
    }

    /// Returns the bandwidth of the packet.
    // Upstream C: src/opus_decoder.c:opus_packet_get_bandwidth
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

    /// Returns the number of channels of the packet.
    // Upstream C: src/opus_decoder.c:opus_packet_get_nb_channels
    #[must_use]
    pub(crate) fn channels(self) -> Channels {
        if self.0 & 0x4 != 0 {
            Channels::Stereo
        } else {
            Channels::Mono
        }
    }

    /// Returns the codec mode of the packet.
    // Upstream C: src/opus_decoder.c:opus_packet_get_mode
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

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    // The coded length is 2^32 + 238, so a 32-bit sum compared only at its end would accept it.
    #[test]
    fn parse_frames_rejects_a_padding_length_above_32_bits() {
        let mut packet = vec![255; 2 + 16_909_321];
        packet[..2].copy_from_slice(&[0x03, 0x41]);
        packet.resize(packet.len() + 1 + 300, 0);
        assert!(matches!(
            parse_frames(&packet, Framing::Standard),
            Err(Error::InvalidPacket)
        ));
    }
}
