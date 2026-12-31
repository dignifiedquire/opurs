//! Opus packet merging and splitting.
// Upstream C: `src/repacketizer.c`

use alloc::vec::Vec;
use core::ops::Range;

use crate::{
    error::{Error, Result},
    opus::{
        extensions::{
            Extension, ExtensionData, ExtensionIterator, ExtensionRange, write_extensions,
        },
        packet::{Framing, MAX_FRAMES, Packet, Toc, count_frames, encode_size, parse_frames},
    },
};

/// No extensions for the padding of a packet.
pub(crate) const NO_EXTENSIONS: &[ExtensionData] = &[];

/// The bytes padding adds to a packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fill {
    /// Only the bytes the extensions take.
    Extensions,
    /// Every byte up to the new length.
    Length,
}

/// Merges multiple Opus packets into a single packet, or splits packets that have been merged.
///
/// Splitting valid Opus packets is always guaranteed to succeed, whereas merging
/// valid packets only succeeds if all frames have the same mode, bandwidth, frame
/// size, and channel count, and when the total duration of the merged packet is no
/// more than 120 ms. The 120 ms limit comes from the specification and limits
/// decoder memory requirements at a point where framing overhead becomes
/// negligible.
///
/// The repacketizer currently only operates on elementary Opus streams. It will
/// not manipulate multistream packets successfully, except in the degenerate case
/// where they consist of data from a single stream.
///
/// The repacketizing process starts with creating a repacketizer state with
/// [`Repacketizer::new`]. Then the application should submit packets with
/// [`Repacketizer::push`], extract new packets with [`Repacketizer::emit`], and
/// then reset the state for the next set of input packets via
/// [`Repacketizer::clear`].
///
/// For example, to split a sequence of packets into individual frames:
///
/// ```
/// use opurs::{Error, packet::Repacketizer};
///
/// fn split(packets: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, Error> {
///     let mut repacketizer = Repacketizer::new();
///     let mut frames = Vec::new();
///     for packet in packets {
///         repacketizer.push(packet)?;
///         for i in 0..repacketizer.frame_count() {
///             let mut out = [0u8; 1276];
///             let len = repacketizer.emit(i..i + 1, &mut out)?;
///             frames.push(out[..len].to_vec());
///         }
///         repacketizer.clear();
///     }
///     Ok(frames)
/// }
/// # use opurs::{Application, Channels, Encoder, SampleRate};
/// # let (rate, application) = (SampleRate::Hz48000, Application::RestrictedLowDelay);
/// # let mut encoder = Encoder::new(rate, Channels::Mono, application)?;
/// # let mut packet = vec![0u8; 4000];
/// # let len = encoder.encode(&[0i16; 2880], &mut packet)?;
/// # packet.truncate(len);
/// # assert_eq!(split(&[packet])?.len(), 3);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// Alternatively, to combine a sequence of frames into packets that each contain
/// up to `TARGET_DURATION_MS` milliseconds of data:
///
/// ```
/// use opurs::{
///     Error, SampleRate,
///     packet::{Packet, Repacketizer},
/// };
///
/// const TARGET_DURATION_MS: usize = 60;
///
/// fn merge(packets: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, Error> {
///     let mut repacketizer = Repacketizer::new();
///     let mut merged = Vec::new();
///     // A packet has at most 48 frames.
///     let mut out = vec![0u8; 48 * 1277];
///     let mut prev_toc = 0;
///     for data in packets {
///         let packet = Packet::parse(data)?;
///         let queued = repacketizer.frame_count();
///         let frames = queued + packet.frames().len();
///         // If adding the next packet would exceed our target, or it has an
///         // incompatible TOC sequence, output the packets we already have
///         // before submitting it.
///         if queued > 0
///             && (prev_toc & 0xfc != data[0] & 0xfc
///                 || packet.samples_per_frame(SampleRate::Hz48000) * frames
///                     > TARGET_DURATION_MS * 48)
///         {
///             let len = repacketizer.emit(0..queued, &mut out)?;
///             merged.push(out[..len].to_vec());
///             repacketizer.clear();
///         }
///         repacketizer.push(data)?;
///         prev_toc = data[0];
///     }
///     // Output the final, partial packet.
///     let queued = repacketizer.frame_count();
///     if queued > 0 {
///         let len = repacketizer.emit(0..queued, &mut out)?;
///         merged.push(out[..len].to_vec());
///     }
///     Ok(merged)
/// }
/// # use opurs::{Application, Channels, Encoder};
/// # let (rate, application) = (SampleRate::Hz48000, Application::RestrictedLowDelay);
/// # let mut encoder = Encoder::new(rate, Channels::Mono, application)?;
/// # let mut packets = Vec::new();
/// # for samples in [960, 960, 960, 960, 480, 480, 5760, 960] {
/// #     let mut packet = vec![0u8; 4000];
/// #     let len = encoder.encode(&vec![0i16; samples], &mut packet)?;
/// #     packet.truncate(len);
/// #     packets.push(packet);
/// # }
/// # let samples = |packet: &Vec<u8>| Packet::parse(packet).unwrap().samples(rate);
/// # let merged: Vec<usize> = merge(&packets)?.iter().map(samples).collect();
/// # assert_eq!(merged, [2880, 960, 960, 5760, 960]);
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// An alternate way of merging packets is to simply call [`Repacketizer::push`]
/// unconditionally until it fails. At that point, the merged packet can be
/// obtained with [`Repacketizer::emit`] and the input packet for which
/// [`Repacketizer::push`] failed needs to be re-added after a call of
/// [`Repacketizer::clear`].
///
/// Merged packets save the overhead of packet headers, and raise the delay. The
/// audio is not coded again, so it keeps its quality.
// Upstream C: include/opus.h:@ref opus_repacketizer
#[doc(alias = "OpusRepacketizer")]
#[derive(Clone, Default, derive_more::Debug)]
pub struct Repacketizer {
    queue: FrameQueue,
    // `data` holds a copy of every packet queued since the last `clear`, so output never reads the
    // caller's buffers.
    #[debug(skip)]
    data: Vec<u8>,
}

impl Repacketizer {
    /// Creates a new repacketizer, without any packet.
    // Upstream C: src/repacketizer.c:opus_repacketizer_create
    #[doc(alias = "opus_repacketizer_create")]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets the queue of packets waiting to be repacketized.
    ///
    /// This is necessary if the maximum packet duration of 120 ms is reached or if you
    /// wish to submit packets with a different Opus configuration (coding mode, audio
    /// bandwidth, frame size, or channel count). Failure to do so will prevent a new
    /// packet from being added with [`Repacketizer::push`].
    // Upstream C: src/repacketizer.c:opus_repacketizer_init
    #[doc(alias = "opus_repacketizer_init")]
    pub fn clear(&mut self) {
        self.queue = FrameQueue::default();
        self.data.clear();
    }

    /// Adds a packet to the current repacketizer state.
    ///
    /// This packet must match the configuration of any packets already submitted for
    /// repacketization since the last call to [`Repacketizer::clear`]. This means that
    /// it must have the same coding mode, audio bandwidth, frame size, and channel
    /// count. This can be checked in advance by examining the top 6 bits of the first
    /// byte of the packet, and ensuring they match the top 6 bits of the first byte of
    /// any previously submitted packet. The total duration of audio in the repacketizer
    /// state also must not exceed 120 ms, the maximum duration of a single packet, after
    /// adding this packet.
    ///
    /// The contents of the current repacketizer state can be extracted into new packets
    /// using [`Repacketizer::emit`].
    ///
    /// In order to add a packet with a different configuration or to add more audio
    /// beyond 120 ms, you must clear the repacketizer state by calling
    /// [`Repacketizer::clear`]. If a packet is too large to add to the current
    /// repacketizer state, no part of it is added, even if it contains multiple frames,
    /// some of which might fit. If you wish to be able to add parts of such packets, you
    /// should first use another repacketizer to split the packet into pieces and add them
    /// individually.
    ///
    /// The state holds a copy of `packet`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if the packet did not have a valid TOC sequence,
    /// the packet's TOC sequence was not compatible with previously submitted packets
    /// (because the coding mode, audio bandwidth, frame size, or channel count did not
    /// match), or adding this packet would increase the total amount of audio stored in
    /// the repacketizer state to more than 120 ms.
    // Upstream C: src/repacketizer.c:opus_repacketizer_cat
    #[doc(alias = "opus_repacketizer_cat")]
    pub fn push(&mut self, packet: &[u8]) -> Result<()> {
        self.push_framed(packet, Framing::Standard)
    }

    /// Adds a parsed packet to the current repacketizer state.
    ///
    /// This also takes a packet of a single stream from
    /// [`split_multistream`](crate::packet::split_multistream). [`Repacketizer::emit`]
    /// always writes normal Opus packets, so it converts such a packet for a
    /// [`Decoder`](crate::Decoder), or merges multiple packets of the stream. Call
    /// [`Repacketizer::clear`] before the packet of another stream. Without this call,
    /// two streams with the same configuration merge without an error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if the packet is not compatible with previously
    /// submitted packets, or adding it would increase the total amount of audio stored
    /// in the repacketizer state to more than 120 ms, as [`Repacketizer::push`] does.
    ///
    /// A decoder plays a packet with invalid extensions in its padding, but
    /// [`Repacketizer::emit`] returns [`Error::InvalidPacket`] for it.
    /// [`unpad_multistream`] before the split avoids this error, and removes the
    /// extensions of all streams.
    ///
    /// # Examples
    ///
    /// ```
    /// use opurs::{
    ///     Error,
    ///     packet::{Repacketizer, split_multistream},
    /// };
    ///
    /// /// Returns a normal Opus packet for each stream of a multistream packet.
    /// fn split(packet: &[u8], streams: usize) -> Result<Vec<Vec<u8>>, Error> {
    ///     let mut repacketizer = Repacketizer::new();
    ///     let mut packets = Vec::new();
    ///     for stream in split_multistream(packet, streams)? {
    ///         repacketizer.clear();
    ///         repacketizer.push_packet(&stream)?;
    ///         let mut out = vec![0u8; packet.len()];
    ///         let len = repacketizer.emit(0..repacketizer.frame_count(), &mut out)?;
    ///         out.truncate(len);
    ///         packets.push(out);
    ///     }
    ///     Ok(packets)
    /// }
    /// # // Two streams with a frame of 2 bytes. Only the first codes its size.
    /// # let packets = split(&[0xf8, 2, 1, 2, 0xf8, 3, 4], 2)?;
    /// # assert_eq!(packets, [[0xf8, 1, 2], [0xf8, 3, 4]]);
    /// # Ok::<(), Error>(())
    /// ```
    pub fn push_packet(&mut self, packet: &Packet<'_>) -> Result<()> {
        self.push_framed(packet.data, packet.framing)
    }

    // Upstream C: src/repacketizer.c:opus_repacketizer_cat_impl
    fn push_framed(&mut self, data: &[u8], framing: Framing) -> Result<()> {
        let len = self.queue.push(data, self.data.len(), framing)?;
        self.data.extend_from_slice(&data[..len]);
        Ok(())
    }

    /// Returns the total number of frames contained in the packet data submitted so far.
    ///
    /// It counts from the last call to [`Repacketizer::clear`]. This defines the valid
    /// range of frames that can be extracted with [`Repacketizer::emit`].
    // Upstream C: src/repacketizer.c:opus_repacketizer_get_nb_frames
    #[doc(alias = "opus_repacketizer_get_nb_frames")]
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.queue.nb_frames
    }

    /// Constructs a new packet from data previously submitted, and returns its total size.
    ///
    /// - `frames`: The indices of the frames in the current repacketizer state to
    ///   include in the output. `0..repacketizer.frame_count()` returns all the data
    ///   submitted so far in a single packet.
    /// - `out`: The buffer in which to store the output packet. In order to guarantee
    ///   success, this should be at least 1276 bytes for a single frame, or for multiple
    ///   frames, `1277 * frames.len()`. However, `frames.len()` plus the size of all
    ///   packet data submitted to the repacketizer since the last call to
    ///   [`Repacketizer::clear`] is also sufficient, and possibly much smaller.
    ///
    /// Both sizes are for packets without extensions, such as DRED and the quality
    /// extension. The new packet keeps the extensions of its frames, and needs more room
    /// for them. It drops all other padding.
    ///
    /// The frames stay in the repacketizer state, so they can be extracted again.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `frames` was an invalid range of frames, empty or
    /// beyond [`Repacketizer::frame_count`], [`Error::BufferTooSmall`] if `out` was
    /// insufficient to contain the complete output packet, and [`Error::InvalidPacket`]
    /// if the padding of a submitted packet holds invalid extensions.
    // Upstream C: src/repacketizer.c:opus_repacketizer_out_range
    #[doc(alias = "opus_repacketizer_out")]
    #[doc(alias = "opus_repacketizer_out_range")]
    pub fn emit(&mut self, frames: Range<usize>, out: &mut [u8]) -> Result<usize> {
        let (framing, fill) = (Framing::Standard, Fill::Extensions);
        self.queue
            .emit(&self.data, frames, out, framing, fill, NO_EXTENSIONS)
    }
}

/// The frames of queued packets.
///
/// The packets are in a buffer that every call gets.
#[derive(Clone, Copy, Debug)]
struct FrameQueue {
    toc: u8,
    nb_frames: usize,
    /// Offset of each frame in the buffer.
    frames: [u32; MAX_FRAMES],
    len: [u16; MAX_FRAMES],
    framesize: usize,
    /// Start and end of each padding in the buffer, which are equal without padding.
    paddings: [[u32; 2]; MAX_FRAMES],
    padding_nb_frames: [u8; MAX_FRAMES],
}

impl Default for FrameQueue {
    // Upstream C: src/repacketizer.c:opus_repacketizer_init
    fn default() -> Self {
        Self {
            toc: 0,
            nb_frames: 0,
            frames: [0; MAX_FRAMES],
            len: [0; MAX_FRAMES],
            framesize: 0,
            paddings: [[0; 2]; MAX_FRAMES],
            padding_nb_frames: [0; MAX_FRAMES],
        }
    }
}

impl FrameQueue {
    /// Adds the packet at the start of `data`, and returns its length.
    ///
    /// `offset` is the place of the packet in the buffer.
    // Upstream C: src/repacketizer.c:opus_repacketizer_cat_impl
    fn push(&mut self, data: &[u8], offset: usize, framing: Framing) -> Result<usize> {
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
        // The casts below keep every position up to this one.
        if u32::try_from(offset + layout.packet_len()).is_err() {
            return Err(Error::InvalidPacket);
        }
        let base = self.nb_frames;
        let slots = self.frames[base..].iter_mut().zip(&mut self.len[base..]);
        for ((frame, len), range) in slots.zip(layout.frames()) {
            *frame = (offset + range.start) as u32;
            *len = range.len() as u16;
        }
        self.nb_frames += curr_nb_frames;

        // The first frame of the packet holds the padding of all its frames.
        self.paddings[base..self.nb_frames].fill([0; 2]);
        self.padding_nb_frames[base..self.nb_frames].fill(0);
        let padding = layout.padding();
        if !padding.is_empty() {
            self.paddings[base] = [padding.start, padding.end].map(|i| (offset + i) as u32);
            self.padding_nb_frames[base] = curr_nb_frames as u8;
        }

        Ok(layout.packet_len())
    }

    /// Constructs a new packet from the frames of `range`, with `extensions` in its padding.
    ///
    /// `packets` is the buffer with the queued packets. The new packet also keeps
    /// the extensions that its frames have already.
    // Upstream C: src/repacketizer.c:opus_repacketizer_out_range_impl
    fn emit<D: AsRef<[u8]> + Clone>(
        &self,
        packets: &[u8],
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
                let [start, end] = self.paddings[slot].map(|i| i as usize);
                if start == end || slot + nb_frames <= range.start {
                    return None;
                }
                let mut iter = ExtensionIterator::new(&packets[start..end], nb_frames);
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
            let (len, frame) = (usize::from(len), frame as usize);
            data[ptr..ptr + len].copy_from_slice(&packets[frame..frame + len]);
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

    /// Writes `packet`, the only one in the queue, to `out` without its padding.
    // Upstream C: src/repacketizer.c:opus_packet_unpad
    fn unpad(&mut self, packet: &[u8], out: &mut [u8], framing: Framing) -> Result<usize> {
        self.paddings = [[0; 2]; MAX_FRAMES];
        let range = 0..self.nb_frames;
        let len = self.emit(packet, range, out, framing, Fill::Extensions, NO_EXTENSIONS)?;
        debug_assert!(len > 0 && len <= packet.len());
        Ok(len)
    }
}

/// Merges the packets that follow each other in `packets`, and returns the size of the new packet.
///
/// `lens` holds the length of each packet, and `framing` is the one of the new
/// packet.
///
/// # Errors
///
/// Returns [`Error::InternalError`] if [`Repacketizer::push`] would reject a packet,
/// and otherwise the errors of [`Repacketizer::emit`].
// Out of line, so the queue takes no stack while the encoder runs.
#[inline(never)]
pub(crate) fn merge_packets(
    packets: &[u8],
    lens: &[usize],
    out: &mut [u8],
    framing: Framing,
    fill: Fill,
) -> Result<usize> {
    let mut queue = FrameQueue::default();
    let mut offset = 0;
    for &len in lens {
        let packet = &packets[offset..offset + len];
        queue
            .push(packet, offset, Framing::Standard)
            .map_err(|_| Error::InternalError)?;
        offset += len;
    }
    queue.emit(
        packets,
        0..queue.nb_frames,
        out,
        framing,
        fill,
        NO_EXTENSIONS,
    )
}

/// Pads the packet in `data[..len]` to at most `new_len` bytes with `extensions`, and returns its
/// new length, or 0 if it has that length already.
///
/// `copy` receives the packet, and allocates memory only if it has no room for it.
// Out of line, so the queue takes no stack while the encoder runs.
// Upstream C: src/repacketizer.c:opus_packet_pad_impl
#[inline(never)]
pub(crate) fn pad_packet<D: AsRef<[u8]> + Clone>(
    data: &mut [u8],
    len: usize,
    new_len: usize,
    fill: Fill,
    extensions: &[ExtensionData<D>],
    copy: &mut Vec<u8>,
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

    let mut queue = FrameQueue::default();
    let packet_len = queue.push(&data[..len], 0, Framing::Standard)?;
    copy.clear();
    copy.extend_from_slice(&data[..packet_len]);

    let range = 0..queue.nb_frames;
    let data = &mut data[..new_len];
    queue.emit(copy, range, data, Framing::Standard, fill, extensions)
}

/// Pads the packet in `data[..len]` to at most `new_len` bytes with `extensions`, and returns its
/// new length, or 0 if it has that length already.
// Upstream C: src/repacketizer.c:opus_packet_pad_impl
pub fn pad_with_extensions(
    data: &mut [u8],
    len: usize,
    new_len: usize,
    fill: Fill,
    extensions: &[ExtensionData],
) -> Result<usize> {
    pad_packet(data, len, new_len, fill, extensions, &mut Vec::new())
}

/// Pads a given Opus packet to a larger size (possibly changing the TOC sequence).
///
/// - `buf`: The buffer containing the packet to pad. Its length is the size of the
///   packet after padding, and must be at least as large as `len`.
/// - `len`: The size of the packet. This must be at least 1.
///
/// The packet decodes to the same audio.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` was less than 1 or `buf` is shorter than
/// `len`, [`Error::InvalidPacket`] if `buf[..len]` did not contain a valid Opus
/// packet or its padding holds invalid extensions, and [`Error::BufferTooSmall`] in
/// the rare case that the extensions grow and do not fit. The contents of `buf` are
/// unspecified after an error.
// Upstream C: src/repacketizer.c:opus_packet_pad
#[doc(alias = "opus_packet_pad")]
pub fn pad(buf: &mut [u8], len: usize) -> Result<()> {
    pad_with_extensions(buf, len, buf.len(), Fill::Length, &[]).map(|_| ())
}

/// Adds extensions to a given Opus packet, and returns its new size.
///
/// - `buf`: The buffer containing the packet. Its length is the maximum size of the
///   packet with the extensions.
/// - `len`: The size of the packet. This must be at least 1.
/// - `extensions`: The extensions, in any order of their frames. The order within
///   each frame is significant, and stays.
///
/// A decoder that does not support the new extensions ignores them. The packet keeps the
/// extensions that it has already, after the new ones of the same frame, and loses all
/// other padding. [`pad`] brings the result to a fixed size.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` was less than 1, `buf` is shorter than `len`, or
/// the packet does not have the frame of an extension, [`Error::BufferTooSmall`] if
/// `buf` was insufficient to contain the complete new packet, and
/// [`Error::InvalidPacket`] if `buf[..len]` did not contain a valid Opus packet or its
/// padding holds invalid extensions. After an error, `buf[..len]` still holds the
/// packet.
///
/// # Examples
///
/// This adds an extension with an experimental ID to a new packet:
///
/// ```
/// use opurs::{
///     Application, Channels, Encoder, SampleRate,
///     packet::{Extension, Packet, add_extensions},
/// };
///
/// let rate = SampleRate::Hz48000;
/// let mut encoder = Encoder::new(rate, Channels::Mono, Application::Voip)?;
/// let mut buf = [0u8; 1500];
/// let len = encoder.encode(&[0i16; 960], &mut buf)?;
///
/// // The experiment 7 in version 1, for the first and only frame.
/// let extension = Extension::new(120, 0, &[7, 1, b'h', b'i'])?;
/// let len = add_extensions(&mut buf, len, &[extension])?;
///
/// let packet = Packet::parse(&buf[..len])?;
/// assert_eq!(packet.extensions().next(), Some(Ok(extension)));
/// # Ok::<(), opurs::Error>(())
/// ```
///
/// After [`unpad`], it can keep a part of the extensions, here all except DRED:
///
/// ```
/// use opurs::{
///     Error,
///     packet::{Extension, Packet, add_extensions, unpad},
/// };
///
/// fn remove_dred(packet: &[u8]) -> Result<Vec<u8>, Error> {
///     let mut extensions = Packet::parse(packet)?
///         .extensions()
///         .collect::<Result<Vec<Extension>, Error>>()?;
///     extensions.retain(|extension| extension.id() != 126);
///
///     let mut out = packet.to_vec();
///     let len = unpad(&mut out)?;
///     let len = add_extensions(&mut out, len, &extensions)?;
///     out.truncate(len);
///     Ok(out)
/// }
/// # // A frame without data, and padding with the extensions 126 and 120.
/// # let packet = [0xf8 | 3, 0x41, 7, 126 << 1 | 1, 2, b'D', 12, 120 << 1, 7, 1];
/// # assert_eq!(remove_dred(&packet)?, [0xf8 | 3, 0x41, 3, 120 << 1, 7, 1]);
/// # Ok::<(), Error>(())
/// ```
// Upstream C: src/repacketizer.c:opus_packet_pad_impl
pub fn add_extensions(buf: &mut [u8], len: usize, extensions: &[Extension<'_>]) -> Result<usize> {
    if len == 0 || len > buf.len() {
        return Err(Error::BadArg);
    }
    let packet = buf[..len].to_vec();
    let mut queue = FrameQueue::default();
    queue.push(&packet, 0, Framing::Standard)?;
    let extensions: Vec<_> = extensions.iter().map(|extension| extension.0).collect();
    let range = 0..queue.nb_frames;
    let (framing, fill) = (Framing::Standard, Fill::Extensions);
    let new_len = queue.emit(&packet, range, buf, framing, fill, &extensions);
    if new_len.is_err() {
        buf[..len].copy_from_slice(&packet);
    }
    new_len
}

/// Removes all padding from a given Opus packet and rewrites the TOC sequence to minimize space
/// usage.
///
/// `buf` holds the packet to strip. The result is the new size of the packet at the
/// start of `buf`. The extensions in the padding are lost, such as DRED and the
/// quality extension.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `buf` is empty, and [`Error::InvalidPacket`] if it
/// did not contain a valid Opus packet.
// Upstream C: src/repacketizer.c:opus_packet_unpad
#[doc(alias = "opus_packet_unpad")]
pub fn unpad(buf: &mut [u8]) -> Result<usize> {
    if buf.is_empty() {
        return Err(Error::BadArg);
    }
    let mut queue = FrameQueue::default();
    let packet_len = queue.push(buf, 0, Framing::Standard)?;
    let packet = buf[..packet_len].to_vec();
    queue.unpad(&packet, buf, Framing::Standard)
}

/// Pads a given Opus multistream packet to a larger size (possibly changing the TOC sequence).
///
/// - `buf`: The buffer containing the packet to pad. Its length is the size of the
///   packet after padding, and must be at least as large as `len`.
/// - `len`: The size of the packet. This must be at least 1.
/// - `streams`: The number of streams (not channels) in the packet. This must be at
///   least 1.
///
/// The last stream takes the padding.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` was less than 1, `buf` is shorter than `len`
/// or `buf[..len]` ends before the last stream, [`Error::InvalidPacket`] if it did
/// not contain a valid multistream packet or the padding of its last stream holds
/// invalid extensions, and [`Error::BufferTooSmall`] as for [`pad`]. The contents of
/// `buf` are unspecified after an error.
// Upstream C: src/repacketizer.c:opus_multistream_packet_pad
#[doc(alias = "opus_multistream_packet_pad")]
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

/// Removes all padding from a given Opus multistream packet and rewrites the TOC sequence to
/// minimize space usage.
///
/// `buf` holds the packet to strip, and `streams` is the number of streams (not
/// channels) in the packet. This must be at least 1. The result is the new size of
/// the packet at the start of `buf`. The extensions in the padding are lost, as for
/// [`unpad`].
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `buf` is empty, and [`Error::InvalidPacket`] if it
/// did not contain a valid multistream packet.
// Upstream C: src/repacketizer.c:opus_multistream_packet_unpad
#[doc(alias = "opus_multistream_packet_unpad")]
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
        let mut queue = FrameQueue::default();
        let packet_len = queue.push(&buf[src_offset..], 0, framing)?;
        let packet = buf[src_offset..src_offset + packet_len].to_vec();

        let remaining = buf.len() - src_offset;
        let out = &mut buf[dst_offset..dst_offset + remaining];
        dst_offset += queue.unpad(&packet, out, framing)?;
        src_offset += packet_len;
    }

    Ok(dst_offset)
}
