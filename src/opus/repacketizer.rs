//! Opus packet merging and splitting.
//!
//! Upstream C: `src/repacketizer.c`

use alloc::vec::Vec;
use core::{array, ops::Range};

use crate::{
    error::{Error, Result},
    opus::{
        extensions::{ExtensionData, ExtensionIterator, ExtensionRange, write_extensions},
        packet::{Framing, MAX_FRAMES, Toc, count_frames, encode_size, parse_frames},
    },
};

/// The bytes padding adds to a packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fill {
    /// Only the bytes the extensions take.
    Extensions,
    /// Every byte up to the new length.
    Length,
}

/// A queue of Opus frames, merged into new packets or split out of existing ones.
///
/// Every queued frame has the same mode, bandwidth, frame size and channel count, and together
/// they last at most 120 ms. Splitting valid packets always succeeds. Only elementary streams are
/// supported, so a multistream packet is handled only when it holds a single stream.
///
/// Merged packets save the overhead of packet headers, and raise the delay. The
/// audio is not coded again, so it keeps its quality.
///
/// # Examples
///
/// ```
/// use opurs::{Application, Channels, Encoder, SampleRate, packet::Repacketizer};
///
/// let rate = SampleRate::Hz48000;
/// let mut encoder = Encoder::new(rate, Channels::Mono, Application::RestrictedLowDelay)?;
/// let mut repacketizer = Repacketizer::new();
/// let mut packet = [0u8; 1500];
///
/// // Merges three packets of 20 ms into one of 60 ms.
/// for _ in 0..3 {
///     let len = encoder.encode(&[0i16; 960], &mut packet)?;
///     repacketizer.push(&packet[..len])?;
/// }
/// let mut merged = [0u8; 3 * 1277];
/// let len = repacketizer.emit(0..3, &mut merged)?;
///
/// // Splits the merged packet into its frames.
/// repacketizer.clear();
/// repacketizer.push(&merged[..len])?;
/// for i in 0..repacketizer.frame_count() {
///     let len = repacketizer.emit(i..i + 1, &mut packet)?;
///     assert!(len > 0);
/// }
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Upstream C: include/opus.h:@ref opus_repacketizer
#[derive(Clone, derive_more::Debug)]
pub struct Repacketizer {
    toc: u8,
    nb_frames: usize,
    // Each frame is an offset into `data`. `data` holds a copy of every packet queued since the
    // last `clear`, so output never reads the caller's buffers.
    frames: [usize; MAX_FRAMES],
    #[debug(skip)]
    data: Vec<u8>,
    len: [u16; MAX_FRAMES],
    framesize: usize,
    // Each padding is a range of `data`.
    paddings: [Option<Range<usize>>; MAX_FRAMES],
    padding_nb_frames: [u8; MAX_FRAMES],
}

impl Default for Repacketizer {
    /// Create a zeroed repacketizer state.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_init
    fn default() -> Self {
        Self {
            toc: 0,
            nb_frames: 0,
            frames: [0; MAX_FRAMES],
            data: Vec::new(),
            len: [0; MAX_FRAMES],
            framesize: 0,
            paddings: array::from_fn(|_| None),
            padding_nb_frames: [0; MAX_FRAMES],
        }
    }
}

impl Repacketizer {
    /// Creates an empty repacketizer.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_create
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty repacketizer with room for `bytes` of queued packets.
    #[must_use]
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            data: Vec::with_capacity(bytes),
            ..Self::default()
        }
    }

    /// Makes room for `bytes` of queued packets in total.
    pub(crate) fn reserve(&mut self, bytes: usize) {
        self.data
            .reserve_exact(bytes.saturating_sub(self.data.len()));
    }

    /// Drops every queued frame.
    ///
    /// The queue then takes frames of any mode, bandwidth, size and channel count.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_init
    pub fn clear(&mut self) {
        self.nb_frames = 0;
        self.data.clear();
        self.paddings = array::from_fn(|_| None);
        self.padding_nb_frames = [0; MAX_FRAMES];
    }

    /// Queues every frame of `packet`, or none of them.
    ///
    /// The queue keeps a copy. Two packets fit together if the top 6 bits of their first bytes are
    /// equal, because these hold the mode, bandwidth, frame size and channel count.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if `packet` is invalid, if it does not fit the queued
    /// frames, or if the queue would exceed 120 ms. After [`Repacketizer::clear`], the queue takes
    /// any valid packet.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_cat
    pub fn push(&mut self, packet: &[u8]) -> Result<()> {
        self.push_framed(packet, Framing::Standard)
    }

    /// Returns the number of queued frames, the end of the range [`Repacketizer::emit`] takes.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_get_nb_frames
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.nb_frames
    }

    /// Writes the queued frames in `frames` as a single packet into `out`, and returns its length.
    ///
    /// The frames stay in the queue. An `out` of 1277 bytes per frame suffices, unless the queued
    /// packets carry extensions. The new packet keeps them, and drops all other padding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `frames` is empty or ends past the queue,
    /// [`Error::BufferTooSmall`] if the packet does not fit in `out`, and [`Error::InvalidPacket`]
    /// if the padding of a queued packet holds invalid extensions.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range
    pub fn emit(&mut self, frames: Range<usize>, out: &mut [u8]) -> Result<usize> {
        self.emit_framed(frames, out, Framing::Standard, Fill::Extensions)
    }

    /// Internal packet enqueue path with optional self-delimited parsing.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_cat_impl
    pub(crate) fn push_framed(&mut self, data: &[u8], framing: Framing) -> Result<()> {
        // Validate TOC compatibility with previously queued frames.
        if data.is_empty() {
            return Err(Error::InvalidPacket);
        }
        if self.nb_frames == 0 {
            self.toc = data[0];
            self.framesize = Toc(data[0]).samples_per_frame(8000);
        } else if self.toc & 0xfc != data[0] & 0xfc {
            return Err(Error::InvalidPacket);
        }
        let curr_nb_frames = count_frames(data)?;
        if curr_nb_frames == 0 {
            return Err(Error::InvalidPacket);
        }

        // Check the 120 ms maximum packet size
        if (curr_nb_frames + self.nb_frames) * self.framesize > 960 {
            return Err(Error::InvalidPacket);
        }

        let layout = parse_frames(data, framing)?;
        // The positions in the layout move with the copy of the packet.
        let offset = self.data.len();
        let base = self.nb_frames;
        let slots = self.frames[base..].iter_mut().zip(&mut self.len[base..]);
        for ((frame, len), range) in slots.zip(layout.frames()) {
            *frame = offset + range.start;
            *len = range.len() as u16;
        }
        self.data.extend_from_slice(&data[..layout.packet_len()]);
        self.nb_frames += curr_nb_frames;

        // The first frame of the packet holds the padding of all its frames.
        self.paddings[base..self.nb_frames].fill(None);
        self.padding_nb_frames[base..self.nb_frames].fill(0);
        let padding = layout.padding();
        if !padding.is_empty() {
            self.paddings[base] = Some(offset + padding.start..offset + padding.end);
            self.padding_nb_frames[base] = curr_nb_frames as u8;
        }

        Ok(())
    }

    /// Internal wrapper for `emit_with_extensions` when no extensions are supplied.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range_impl
    pub(crate) fn emit_framed(
        &mut self,
        range: Range<usize>,
        data: &mut [u8],
        framing: Framing,
        fill: Fill,
    ) -> Result<usize> {
        self.emit_with_extensions::<Vec<u8>>(range, data, framing, fill, &[])
    }

    /// Like `emit_framed` but also embeds extension data into the packet padding.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range_impl
    pub(crate) fn emit_with_extensions<D: AsRef<[u8]> + Clone>(
        &mut self,
        range: Range<usize>,
        data: &mut [u8],
        framing: Framing,
        fill: Fill,
        extensions: &[ExtensionData<D>],
    ) -> Result<usize> {
        if range.is_empty() || range.end > self.nb_frames {
            return Err(Error::BadArg);
        }

        let maxlen = data.len();
        let count = range.len();
        let len = &self.len[range.clone()];
        let frames = &self.frames[range.clone()];

        // A packet that starts before the range can hold extensions of frames in the range.
        let mut ext_ranges = (0..range.end)
            .filter_map(|slot| {
                let nb_frames = usize::from(self.padding_nb_frames[slot]);
                let padding = self.paddings[slot].clone()?;
                if slot + nb_frames <= range.start {
                    return None;
                }
                let mut iter = ExtensionIterator::new(&self.data[padding], nb_frames);
                iter.set_frame_max(range.end - slot);
                Some(ExtensionRange {
                    iter,
                    begin: range.start.saturating_sub(slot),
                    output: slot.saturating_sub(range.start),
                })
            })
            .peekable();

        let delimiter_size = if framing == Framing::SelfDelimited {
            1 + usize::from(len[count - 1] >= 252)
        } else {
            0
        };
        let mut tot_size = delimiter_size;

        let mut ptr = 0;
        if count == 1 {
            // Code 0
            tot_size += usize::from(len[0]) + 1;
            if tot_size > maxlen {
                return Err(Error::BufferTooSmall);
            }
            data[ptr] = self.toc & 0xfc;
            ptr += 1;
        } else if count == 2 {
            if len[1] == len[0] {
                // Code 1
                tot_size += 2 * usize::from(len[0]) + 1;
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = self.toc & 0xfc | 0x1;
                ptr += 1;
            } else {
                // Code 2
                tot_size +=
                    usize::from(len[0]) + usize::from(len[1]) + 2 + usize::from(len[0] >= 252);
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = self.toc & 0xfc | 0x2;
                ptr += 1;
                ptr += encode_size(usize::from(len[0]), &mut data[ptr..]);
            }
        }

        let needs_padding = fill == Fill::Length && tot_size < maxlen;
        let has_ext_source = !extensions.is_empty() || ext_ranges.peek().is_some();
        let mut ext_len = 0;
        let mut ones = 0..0;
        if count > 2 || needs_padding || has_ext_source {
            // Code 3
            let is_vbr = len.iter().any(|&frame_len| frame_len != len[0]);
            let mut code3_size = delimiter_size + 2;
            if is_vbr {
                for &frame_len in &len[..count - 1] {
                    code3_size += 1 + usize::from(frame_len >= 252) + usize::from(frame_len);
                }
                code3_size += usize::from(len[count - 1]);
            } else {
                code3_size += count * usize::from(len[0]);
            }
            let mut pad_amount = if fill == Fill::Length {
                maxlen.saturating_sub(code3_size)
            } else {
                0
            };
            if has_ext_source {
                // Without an extension in the range, a code 0, 1 or 2 packet can still fit, so a
                // code 3 size above `maxlen` is no error yet. The extensions move to their place
                // once their size is known.
                let pad_begin = code3_size.min(maxlen);
                ext_len = write_extensions(&mut data[pad_begin..], extensions, ext_ranges, count)?;
                if ext_len > 0 && fill == Fill::Extensions {
                    pad_amount = ext_len + ext_len.div_ceil(254);
                }
            }
            if count > 2 || needs_padding || ext_len > 0 {
                if code3_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                ptr = 0;
                data[ptr] = self.toc & 0xfc | 0x3;
                ptr += 1;
                data[ptr] = count as u8 | if is_vbr { 0x80 } else { 0 };
                ptr += 1;
                if pad_amount != 0 {
                    let nb_255s = (pad_amount - 1) / 255;
                    data[1] |= 0x40;
                    if code3_size + ext_len + nb_255s + 1 > maxlen {
                        return Err(Error::BufferTooSmall);
                    }
                    let ext_begin = code3_size + pad_amount - ext_len;
                    data.copy_within(code3_size..code3_size + ext_len, ext_begin);
                    // Prepend 0x01 padding
                    ones = code3_size + nb_255s + 1..ext_begin;
                    for _i in 0..nb_255s {
                        data[ptr] = 255;
                        ptr += 1;
                    }
                    data[ptr] = (pad_amount - 255 * nb_255s - 1) as u8;
                    ptr += 1;
                }
                if is_vbr {
                    for &frame_len in &len[..count - 1] {
                        ptr += encode_size(usize::from(frame_len), &mut data[ptr..]);
                    }
                }
                tot_size = code3_size + pad_amount;
            }
        }

        if framing == Framing::SelfDelimited {
            let sdlen = encode_size(usize::from(len[count - 1]), &mut data[ptr..]);
            ptr += sdlen;
        }

        // Copy payload frames.
        for (&len, &frame) in len.iter().zip(frames) {
            let len = usize::from(len);
            data[ptr..ptr + len].copy_from_slice(&self.data[frame..frame + len]);
            ptr += len;
        }
        // Fill 0x01 padding bytes between header and extensions
        data[ones].fill(0x01);
        if fill == Fill::Length && ext_len == 0 {
            // Fill padding with zeros.
            data[ptr..].fill(0);
        }

        Ok(tot_size)
    }

    /// Pads the packet in `data[..len]` to at most `new_len` bytes with `extensions`, and returns
    /// its new length, or 0 if it has that length already.
    ///
    /// This repacketizer drops its queued frames, and then holds the packet.
    ///
    /// Upstream C: src/repacketizer.c:opus_packet_pad_impl
    pub(crate) fn pad_packet<D: AsRef<[u8]> + Clone>(
        &mut self,
        data: &mut [u8],
        len: usize,
        new_len: usize,
        fill: Fill,
        extensions: &[ExtensionData<D>],
    ) -> Result<usize> {
        if len == 0 {
            return Err(Error::BadArg);
        }
        if len == new_len {
            return Ok(0);
        } else if len > new_len {
            return Err(Error::BadArg);
        }
        if new_len > data.len() {
            return Err(Error::BadArg);
        }

        self.clear();
        self.push_framed(&data[..len], Framing::Standard)?;

        self.emit_with_extensions(
            0..self.nb_frames,
            &mut data[..new_len],
            Framing::Standard,
            fill,
            extensions,
        )
    }
}

/// Pads the packet in `data[..len]` to at most `new_len` bytes with `extensions`, and returns its
/// new length, or 0 if it has that length already.
///
/// Upstream C: src/repacketizer.c:opus_packet_pad_impl
pub fn pad_with_extensions(
    data: &mut [u8],
    len: usize,
    new_len: usize,
    fill: Fill,
    extensions: &[ExtensionData],
) -> Result<usize> {
    Repacketizer::default().pad_packet(data, len, new_len, fill, extensions)
}

/// Pads the packet in `buf[..len]` to fill `buf`.
///
/// The packet decodes to the same audio. Its first byte can change, because that byte also codes
/// how the frames are laid out.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` is zero or exceeds `buf.len()`, [`Error::InvalidPacket`] if
/// `buf[..len]` is not a valid packet or its padding holds invalid extensions, and
/// [`Error::BufferTooSmall`] in the rare case that the extensions grow and do not fit. The
/// contents of `buf` are unspecified after an error.
///
/// Upstream C: src/repacketizer.c:opus_packet_pad
pub fn pad(buf: &mut [u8], len: usize) -> Result<()> {
    pad_with_extensions(buf, len, buf.len(), Fill::Length, &[]).map(|_| ())
}

/// Removes all padding from the packet in `buf`, and returns the packet's new length.
///
/// The extensions in the padding are lost, such as DRED and the quality extension. The packet
/// takes the shortest layout for its frames, so it can shrink even without padding.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `buf` is empty, and [`Error::InvalidPacket`] if it is not a valid
/// packet.
///
/// Upstream C: src/repacketizer.c:opus_packet_unpad
pub fn unpad(buf: &mut [u8]) -> Result<usize> {
    if buf.is_empty() {
        return Err(Error::BadArg);
    }
    let mut rp = Repacketizer::default();
    rp.push_framed(buf, Framing::Standard)?;
    rp.paddings[..rp.nb_frames].fill(None);
    let len = rp.emit_framed(0..rp.nb_frames, buf, Framing::Standard, Fill::Extensions)?;
    debug_assert!(len > 0 && len <= buf.len());
    Ok(len)
}

/// Pads the last stream of the multistream packet of `streams` streams in `buf[..len]` to fill
/// `buf`.
///
/// `streams` counts the streams of the packet, and is at least 1. A stream holds one or two
/// channels.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` is zero or exceeds `buf.len()`, [`Error::InvalidPacket`] if
/// `buf[..len]` is not a valid multistream packet or the padding of its last stream holds invalid
/// extensions, and [`Error::BufferTooSmall`] as for [`pad`]. The contents of `buf` are unspecified
/// after an error.
///
/// Upstream C: src/repacketizer.c:opus_multistream_packet_pad
pub fn pad_multistream(buf: &mut [u8], len: usize, streams: usize) -> Result<()> {
    if len == 0 || len > buf.len() {
        return Err(Error::BadArg);
    }
    if len == buf.len() {
        return Ok(());
    }

    // Seek to the final stream packet (self-delimited for all preceding streams).
    let mut offset = 0;
    for _ in 1..streams {
        offset += parse_frames(&buf[offset..len], Framing::SelfDelimited)?.packet_len();
    }

    pad(&mut buf[offset..], len - offset)
}

/// Removes all padding from every stream of the multistream packet of `streams` streams in
/// `buf`, and returns the packet's new length.
///
/// `streams` is as for [`pad_multistream`]. The extensions in the padding are lost, as for
/// [`unpad`].
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `buf` is empty, and [`Error::InvalidPacket`] if it is not a valid
/// multistream packet.
///
/// Upstream C: src/repacketizer.c:opus_multistream_packet_unpad
pub fn unpad_multistream(buf: &mut [u8], streams: usize) -> Result<usize> {
    if buf.is_empty() {
        return Err(Error::BadArg);
    }

    let mut src_offset = 0;
    let mut dst_offset = 0;

    for stream in 0..streams {
        let framing = if stream + 1 == streams {
            Framing::Standard
        } else {
            Framing::SelfDelimited
        };
        let packet_len = parse_frames(&buf[src_offset..], framing)?.packet_len();

        let mut rp = Repacketizer::default();
        rp.push_framed(&buf[src_offset..src_offset + packet_len], framing)?;
        rp.paddings[..rp.nb_frames].fill(None);

        let remaining = buf.len() - src_offset;
        dst_offset += rp.emit_framed(
            0..rp.nb_frames,
            &mut buf[dst_offset..dst_offset + remaining],
            framing,
            Fill::Extensions,
        )?;
        src_offset += packet_len;
    }

    Ok(dst_offset)
}
