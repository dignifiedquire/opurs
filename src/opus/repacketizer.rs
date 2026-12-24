//! Opus packet merging and splitting.
//!
//! Upstream C: `src/repacketizer.c`

use std::{array, ops::Range};

use crate::{
    error::{Error, Result},
    opus::{
        extensions::ExtensionData,
        packet::{Framing, MAX_FRAMES, Toc, count_frames, encode_size, parse_frames},
    },
};

/// The most extensions a packet's output collects on the stack before it uses the heap.
const STACK_EXTENSIONS: usize = 64;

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
/// Upstream C: include/opus.h:@ref opus_repacketizer
#[derive(Clone, derive_more::Debug)]
pub struct Repacketizer {
    toc: u8,
    nb_frames: i32,
    // Each frame is an offset into `data`. `data` holds a copy of every packet queued since the
    // last `clear`, so output never reads the caller's buffers.
    frames: [usize; MAX_FRAMES],
    #[debug(skip)]
    data: Vec<u8>,
    len: [i16; MAX_FRAMES],
    framesize: i32,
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
    /// Upstream C: src/repacketizer.c:opus_repacketizer_init
    pub fn clear(&mut self) {
        self.nb_frames = 0;
        self.data.clear();
        self.paddings = array::from_fn(|_| None);
        self.padding_nb_frames = [0; MAX_FRAMES];
    }

    /// Queues every frame of `packet`, or none of them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPacket`] if `packet` is invalid, if its TOC configuration differs
    /// from the queued frames', or if the queue would exceed 120 ms.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_cat
    pub fn push(&mut self, packet: &[u8]) -> Result<()> {
        self.push_framed(packet, Framing::Standard)
    }

    /// Returns the number of queued frames.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_get_nb_frames
    #[must_use]
    pub fn frame_count(&self) -> usize {
        usize::try_from(self.nb_frames).unwrap_or_default()
    }

    /// Writes the queued frames in `frames` as a single packet into `out`, and returns its length.
    ///
    /// An `out` of 1277 bytes per frame always suffices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `frames` is empty or ends past the queue, and
    /// [`Error::BufferTooSmall`] if the packet does not fit in `out`.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range
    pub fn emit(&mut self, frames: Range<usize>, out: &mut [u8]) -> Result<usize> {
        let (Ok(begin), Ok(end)) = (i32::try_from(frames.start), i32::try_from(frames.end)) else {
            return Err(Error::BadArg);
        };
        let len = self.emit_framed(begin, end, out, Framing::Standard, Fill::Extensions)?;
        Ok(len as usize)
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
        if curr_nb_frames < 1 {
            return Err(Error::InvalidPacket);
        }

        // Check the 120 ms maximum packet size
        if (curr_nb_frames + self.nb_frames) * self.framesize > 960 {
            return Err(Error::InvalidPacket);
        }

        let mut packet_offset = 0i32;
        let mut padding_len = 0i32;
        let num_frames = parse_frames(
            data,
            framing,
            None,
            Some(&mut self.frames[self.nb_frames as usize..]),
            &mut self.len[self.nb_frames as usize..],
            None,
            Some(&mut packet_offset),
            Some(&mut padding_len),
        )?;

        let base = self.nb_frames as usize;
        // The parser's offsets point into this packet, so they move with its copy.
        let offset = self.data.len();
        if padding_len > 0 {
            if packet_offset < padding_len
                || packet_offset < 0
                || packet_offset as usize > data.len()
            {
                return Err(Error::InvalidPacket);
            }
            let end = packet_offset as usize;
            let start = end - padding_len as usize;
            self.paddings[base] = Some(offset + start..offset + end);
        } else {
            self.paddings[base] = None;
        }
        self.padding_nb_frames[base] = num_frames as u8;

        let end = (packet_offset.max(0) as usize).min(data.len());
        self.data.extend_from_slice(&data[..end]);
        for frame in &mut self.frames[base..base + num_frames as usize] {
            *frame += offset;
        }

        self.nb_frames += curr_nb_frames;

        let mut idx = base + 1;
        let mut remaining_frames = curr_nb_frames;
        while remaining_frames > 1 {
            self.paddings[idx] = None;
            self.padding_nb_frames[idx] = 0;
            idx += 1;
            remaining_frames -= 1;
        }

        Ok(())
    }

    /// Internal wrapper for `emit_with_extensions` when no extensions are supplied.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range_impl
    pub(crate) fn emit_framed(
        &mut self,
        begin: i32,
        end: i32,
        data: &mut [u8],
        framing: Framing,
        fill: Fill,
    ) -> Result<i32> {
        self.emit_with_extensions::<Vec<u8>>(begin, end, data, framing, fill, &[])
    }

    /// Like `emit_framed` but also embeds extension data into the packet padding.
    ///
    /// Upstream C: src/repacketizer.c:opus_repacketizer_out_range_impl
    pub(crate) fn emit_with_extensions<D: AsRef<[u8]>>(
        &mut self,
        begin: i32,
        end: i32,
        data: &mut [u8],
        framing: Framing,
        fill: Fill,
        extensions: &[ExtensionData<D>],
    ) -> Result<i32> {
        use crate::opus::extensions::{ExtensionIterator, write_extensions};

        if begin < 0 || begin >= end || end > self.nb_frames {
            return Err(Error::BadArg);
        }

        let maxlen = data.len() as i32;
        let count = end - begin;
        let len = &self.len[begin as usize..];
        let frames = &self.frames[begin as usize..];

        // C borrows every payload in a stack array. The first extensions stay on the stack here,
        // and a packet with more moves them all to the heap.
        let mut stack = [ExtensionData {
            id: 0,
            frame: 0,
            data: &[][..],
        }; STACK_EXTENSIONS];
        let mut heap = Vec::new();
        let mut ext_count = 0;
        let mut push = |ext| {
            if ext_count < STACK_EXTENSIONS {
                stack[ext_count] = ext;
            } else {
                if ext_count == STACK_EXTENSIONS {
                    heap.extend_from_slice(&stack);
                }
                heap.push(ext);
            }
            ext_count += 1;
        };
        for ext in extensions {
            push(ExtensionData {
                id: ext.id,
                frame: ext.frame,
                data: ext.data.as_ref(),
            });
        }
        for frame_idx in begin..end {
            let slot = frame_idx as usize;
            if let Some(padding) = self.paddings[slot].clone() {
                if self.padding_nb_frames[slot] == 0 {
                    continue;
                }
                let padding = &self.data[padding];
                let mut iter =
                    ExtensionIterator::new(padding, i32::from(self.padding_nb_frames[slot]));
                loop {
                    match iter.next() {
                        Ok(Some(ext)) => push(ExtensionData {
                            id: ext.id,
                            frame: ext.frame + frame_idx - begin,
                            data: &padding[ext.data_offset..ext.data_offset + ext.len],
                        }),
                        Ok(None) => break,
                        Err(_) => return Err(Error::InternalError),
                    }
                }
            }
        }
        let all_extensions = if ext_count <= STACK_EXTENSIONS {
            &stack[..ext_count]
        } else {
            &heap[..]
        };

        let mut tot_size = 0;
        if framing == Framing::SelfDelimited {
            tot_size = 1 + i32::from(len[(count - 1) as usize] >= 252);
        }

        let mut ptr = 0;
        if count == 1 {
            // Code 0
            tot_size += i32::from(len[0]) + 1;
            if tot_size > maxlen {
                return Err(Error::BufferTooSmall);
            }
            data[ptr] = self.toc & 0xfc;
            ptr += 1;
        } else if count == 2 {
            if len[1] == len[0] {
                // Code 1
                tot_size += 2 * i32::from(len[0]) + 1;
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = self.toc & 0xfc | 0x1;
                ptr += 1;
            } else {
                // Code 2
                tot_size += i32::from(len[0]) + i32::from(len[1]) + 2 + i32::from(len[0] >= 252);
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = self.toc & 0xfc | 0x2;
                ptr += 1;
                ptr += encode_size(i32::from(len[0]), &mut data[ptr..]);
            }
        }
        if count > 2 || (fill == Fill::Length && tot_size < maxlen) || ext_count > 0 {
            // Code 3
            let mut vbr: i32 = 0;
            let mut pad_amount: i32;
            let mut ext_len: i32 = 0;
            let mut ext_begin: usize = 0;
            let mut ones_begin: usize = 0;
            let mut ones_end: usize = 0;

            // Restart the header sizing process for the Code 3 / padding path.
            ptr = 0;
            if framing == Framing::SelfDelimited {
                tot_size = 1 + i32::from(len[(count - 1) as usize] >= 252);
            } else {
                tot_size = 0;
            }
            for i in 1..count {
                if len[i as usize] != len[0] {
                    vbr = 1;
                    break;
                }
            }
            if vbr != 0 {
                tot_size += 2;
                for i in 0..count - 1 {
                    tot_size += 1 + i32::from(len[i as usize] >= 252) + i32::from(len[i as usize]);
                }
                tot_size += i32::from(len[(count - 1) as usize]);
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = self.toc & 0xfc | 0x3;
                ptr += 1;
                data[ptr] = (count | 0x80) as u8;
                ptr += 1;
            } else {
                tot_size += count * i32::from(len[0]) + 2;
                if tot_size > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                data[ptr] = (i32::from(self.toc) & 0xfc | 0x3) as u8;
                ptr += 1;
                data[ptr] = count as u8;
                ptr += 1;
            }
            pad_amount = if fill == Fill::Length {
                maxlen - tot_size
            } else {
                0
            };
            if ext_count > 0 {
                // Figure out how much space we need for the extensions
                let max_len = usize::try_from(maxlen - tot_size).unwrap_or(0);
                ext_len = write_extensions(None, max_len, all_extensions, count, Fill::Extensions)?
                    as i32;
                if fill == Fill::Extensions {
                    pad_amount = ext_len
                        + if ext_len > 0 {
                            (ext_len + 253) / 254
                        } else {
                            1
                        };
                }
            }
            if pad_amount != 0 {
                let nb_255s = (pad_amount - 1) / 255;
                data[1] |= 0x40;
                if tot_size + ext_len + nb_255s + 1 > maxlen {
                    return Err(Error::BufferTooSmall);
                }
                ext_begin = (tot_size + pad_amount - ext_len) as usize;
                // Prepend 0x01 padding
                ones_begin = (tot_size + nb_255s + 1) as usize;
                ones_end = (tot_size + pad_amount - ext_len) as usize;
                for _i in 0..nb_255s {
                    data[ptr] = 255;
                    ptr += 1;
                }
                data[ptr] = (pad_amount - 255 * nb_255s - 1) as u8;
                ptr += 1;
                tot_size += pad_amount;
            }
            if vbr != 0 {
                for i in 0..count - 1 {
                    ptr += encode_size(i32::from(len[i as usize]), &mut data[ptr..]);
                }
            }

            // Copy payload frames.
            if framing == Framing::SelfDelimited {
                let sdlen = encode_size(i32::from(len[(count - 1) as usize]), &mut data[ptr..]);
                ptr += sdlen;
            }
            for (&len, &frame) in len.iter().zip(frames).take(count as _) {
                let len = len as usize;
                data[ptr..ptr + len].copy_from_slice(&self.data[frame..frame + len]);
                ptr += len;
            }

            // Write extensions into the padding area
            if ext_len > 0 {
                let written = write_extensions(
                    Some(&mut data[ext_begin..ext_begin + ext_len as usize]),
                    ext_len as usize,
                    all_extensions,
                    count,
                    Fill::Extensions,
                );
                debug_assert_eq!(written, Ok(ext_len as usize));
            }
            // Fill 0x01 padding bytes between header and extensions
            data[ones_begin..ones_end].fill(0x01);
            // Fill remaining padding with zeros (only without extensions).
            if fill == Fill::Length && ext_count == 0 {
                while ptr < data.len() {
                    data[ptr] = 0;
                    ptr += 1;
                }
            }

            return Ok(tot_size);
        }
        if framing == Framing::SelfDelimited {
            let sdlen = encode_size(i32::from(len[(count - 1) as usize]), &mut data[ptr..]);
            ptr += sdlen;
        }

        // Copy payload frames (non-Code 3 path).
        for (&len, &frame) in len.iter().zip(frames).take(count as _) {
            let len = len as usize;
            data[ptr..ptr + len].copy_from_slice(&self.data[frame..frame + len]);
            ptr += len;
        }
        if fill == Fill::Length {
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
    pub(crate) fn pad_packet<D: AsRef<[u8]>>(
        &mut self,
        data: &mut [u8],
        len: i32,
        new_len: i32,
        fill: Fill,
        extensions: &[ExtensionData<D>],
    ) -> Result<i32> {
        if len < 1 {
            return Err(Error::BadArg);
        }
        if len == new_len {
            return Ok(0);
        } else if len > new_len {
            return Err(Error::BadArg);
        }
        if len as usize > data.len() || new_len as usize > data.len() {
            return Err(Error::BadArg);
        }

        self.clear();
        self.push_framed(&data[..len as usize], Framing::Standard)?;

        self.emit_with_extensions(
            0,
            self.nb_frames,
            &mut data[..new_len as usize],
            Framing::Standard,
            fill,
            extensions,
        )
    }
}

/// Pad a packet and optionally embed extension data.
///
/// - `data`: The buffer containing the packet to pad. Must be large enough for `new_len`.
/// - `len`: The current size of the packet.
/// - `new_len`: The desired size after padding.
/// - `fill`: The bytes to add.
/// - `extensions`: Extension data to embed in the packet padding.
///
/// Returns the new packet size, or 0 if the packet has that size already.
///
/// Upstream C: src/repacketizer.c:opus_packet_pad_impl
pub fn pad_with_extensions(
    data: &mut [u8],
    len: i32,
    new_len: i32,
    fill: Fill,
    extensions: &[ExtensionData],
) -> Result<i32> {
    Repacketizer::default().pad_packet(data, len, new_len, fill, extensions)
}

/// Pads the packet in `buf[..len]` to fill `buf`.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` is zero or exceeds `buf.len()`, and
/// [`Error::InvalidPacket`] if `buf[..len]` is not a valid packet.
///
/// Upstream C: src/repacketizer.c:opus_packet_pad
pub fn pad(buf: &mut [u8], len: usize) -> Result<()> {
    let (Ok(len), Ok(new_len)) = (i32::try_from(len), i32::try_from(buf.len())) else {
        return Err(Error::BadArg);
    };
    pad_with_extensions(buf, len, new_len, Fill::Length, &[]).map(|_| ())
}

/// Removes all padding from the packet in `buf`, and returns the packet's new length.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if `buf` is not a valid packet.
///
/// Upstream C: src/repacketizer.c:opus_packet_unpad
pub fn unpad(buf: &mut [u8]) -> Result<usize> {
    if buf.is_empty() {
        return Err(Error::BadArg);
    }
    let mut rp = Repacketizer::default();
    rp.push_framed(buf, Framing::Standard)?;
    for i in 0..rp.nb_frames as usize {
        rp.paddings[i] = None;
    }
    let len = rp.emit_framed(0, rp.nb_frames, buf, Framing::Standard, Fill::Extensions)?;
    debug_assert!(len > 0 && len <= buf.len() as _);
    Ok(len as usize)
}

/// Pads the last stream of the multistream packet of `streams` streams in `buf[..len]` to fill
/// `buf`.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `len` is zero or exceeds `buf.len()`, and
/// [`Error::InvalidPacket`] if `buf[..len]` is not a valid multistream packet.
///
/// Upstream C: src/repacketizer.c:opus_multistream_packet_pad
pub fn pad_multistream(buf: &mut [u8], len: usize, streams: usize) -> Result<()> {
    let (Ok(len), Ok(new_len)) = (i32::try_from(len), i32::try_from(buf.len())) else {
        return Err(Error::BadArg);
    };
    if len < 1 {
        return Err(Error::BadArg);
    }
    if len == new_len {
        return Ok(());
    } else if len > new_len {
        return Err(Error::BadArg);
    }

    let amount = new_len - len;
    let mut offset = 0usize;
    let mut remaining = len;

    // Seek to the final stream packet (self-delimited for all preceding streams).
    for _ in 1..streams {
        if remaining <= 0 {
            return Err(Error::InvalidPacket);
        }
        let mut size = [0i16; MAX_FRAMES];
        let mut packet_offset = 0i32;
        parse_frames(
            &buf[offset..offset + remaining as usize],
            Framing::SelfDelimited,
            None,
            None,
            &mut size,
            None,
            Some(&mut packet_offset),
            None,
        )?;
        offset += packet_offset as usize;
        remaining -= packet_offset;
    }

    pad(
        &mut buf[offset..offset + (remaining + amount) as usize],
        remaining as usize,
    )
}

/// Removes all padding from every stream of the multistream packet of `streams` streams in
/// `buf`, and returns the packet's new length.
///
/// # Errors
///
/// Returns [`Error::InvalidPacket`] if `buf` is not a valid multistream packet.
///
/// Upstream C: src/repacketizer.c:opus_multistream_packet_unpad
pub fn unpad_multistream(buf: &mut [u8], streams: usize) -> Result<usize> {
    let Ok(len) = i32::try_from(buf.len()) else {
        return Err(Error::BadArg);
    };
    if len < 1 {
        return Err(Error::BadArg);
    }

    let mut src_offset = 0usize;
    let mut dst_offset = 0usize;
    let mut remaining = len;

    for stream in 0..streams {
        let framing = if stream + 1 == streams {
            Framing::Standard
        } else {
            Framing::SelfDelimited
        };
        if remaining <= 0 {
            return Err(Error::InvalidPacket);
        }

        let mut size = [0i16; MAX_FRAMES];
        let mut packet_offset = 0i32;
        parse_frames(
            &buf[src_offset..src_offset + remaining as usize],
            framing,
            None,
            None,
            &mut size,
            None,
            Some(&mut packet_offset),
            None,
        )?;

        let mut rp = Repacketizer::default();
        let packet = &buf[src_offset..src_offset + packet_offset as usize];
        rp.push_framed(packet, framing)?;
        for i in 0..rp.nb_frames as usize {
            rp.paddings[i] = None;
        }

        let len = rp.emit_framed(
            0,
            rp.nb_frames,
            &mut buf[dst_offset..dst_offset + remaining as usize],
            framing,
            Fill::Extensions,
        )?;

        dst_offset += len as usize;
        src_offset += packet_offset as usize;
        remaining -= packet_offset;
    }

    Ok(dst_offset)
}
