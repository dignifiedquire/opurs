//! Opus packet extension parsing and generation.
//!
//! Extensions are carried in the padding area of Opus packets.
//! Each extension has an ID (3..127), a frame number, and variable-length data.
//! IDs 0-1 are reserved (padding/separator), ID 2 is "Repeat These Extensions".
//! Due to the repeat mechanism, bitstream order is not always frame order.
//!
//! Upstream C: `src/extensions.c`

use crate::{
    error::Error,
    opus::{packet::MAX_FRAMES, repacketizer::Fill},
};

/// Extension ID 2: "Repeat These Extensions" indicator.
///
/// Upstream C: src/extensions.c:opus_extension_iterator_next
const EXTENSION_ID_REPEAT: u8 = 2;

/// Minimum valid user extension ID.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_generate
const EXTENSION_ID_MIN: u8 = 3;

/// Extension data associated with a specific frame in an Opus packet.
///
/// The payload is owned by default, and `ExtensionData<&[u8]>` borrows it.
///
/// Upstream C: src/opus_private.h:opus_extension_data
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtensionData<D = Vec<u8>> {
    /// The extension ID, from 3 to 127.
    pub id: u8,
    /// The index of the frame in its packet.
    pub frame: usize,
    /// The payload, with at most one byte for an ID below 32.
    pub data: D,
}

impl From<ExtensionData<&[u8]>> for ExtensionData {
    fn from(ext: ExtensionData<&[u8]>) -> Self {
        Self {
            id: ext.id,
            frame: ext.frame,
            data: ext.data.to_vec(),
        }
    }
}

/// Count the number of extensions (excluding real padding, separators, and
/// repeat indicators, but including repeated extensions).
///
/// The count ends at the first malformed extension.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_count
#[cfg(feature = "internals")]
#[must_use]
pub fn count_extensions(data: &[u8], nb_frames: usize) -> usize {
    let mut iter = ExtensionIterator::new(data, nb_frames);
    let mut count = 0;
    while let Ok(Some(_)) = iter.next() {
        count += 1;
    }
    count
}

/// Counts the extensions of each frame into `nb_frame_exts`, with an entry per frame, and returns
/// their sum.
///
/// Counts exclude real padding, frame separators, and repeat indicators, but
/// include repeated extension payloads. The count ends at the first malformed
/// extension.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_count_ext
#[cfg(feature = "internals")]
pub fn count_extensions_per_frame(data: &[u8], nb_frame_exts: &mut [usize]) -> usize {
    nb_frame_exts.fill(0);

    let mut iter = ExtensionIterator::new(data, nb_frame_exts.len());
    let mut count = 0;
    while let Ok(Some(ext)) = iter.next() {
        nb_frame_exts[ext.frame] += 1;
        count += 1;
    }
    count
}

/// Parse extensions from Opus padding data in bitstream order.
///
/// Output order intentionally mirrors the encoded order. Because of repeated
/// extensions, this is not always frame order.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_parse
#[cfg(feature = "internals")]
pub fn parse_extensions(
    data: &[u8],
    max_extensions: usize,
    nb_frames: usize,
) -> Result<Vec<ExtensionData>, Error> {
    let mut iter = ExtensionIterator::new(data, nb_frames);
    let mut extensions = Vec::new();
    while let Some(ext) = iter.next()? {
        if extensions.len() == max_extensions {
            return Err(Error::BufferTooSmall);
        }
        extensions.push(ext.into());
    }
    Ok(extensions)
}

/// Parse extensions from Opus padding data in frame order.
///
/// `nb_frame_exts` must contain the output of
/// [`count_extensions_per_frame`].
/// Like the C API, this excludes padding/separator/repeat-indicator entries.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_parse_ext
#[cfg(feature = "internals")]
pub fn parse_extensions_by_frame(
    data: &[u8],
    max_extensions: usize,
    nb_frame_exts: &[usize],
) -> Result<Vec<ExtensionData>, Error> {
    let nb_frames = nb_frame_exts.len();
    if nb_frames > MAX_FRAMES {
        return Err(Error::BadArg);
    }

    let mut frame_offsets = [0; MAX_FRAMES];
    let mut running = 0;
    for (offset, nb_exts) in frame_offsets.iter_mut().zip(nb_frame_exts) {
        *offset = running;
        running += nb_exts;
    }

    let mut out = vec![
        ExtensionData {
            id: 0,
            frame: 0,
            data: Vec::new(),
        };
        max_extensions
    ];

    let mut iter = ExtensionIterator::new(data, nb_frames);
    let mut count = 0;
    while let Some(ext) = iter.next()? {
        let idx = frame_offsets[ext.frame];
        if idx >= max_extensions {
            return Err(Error::BufferTooSmall);
        }
        frame_offsets[ext.frame] += 1;
        out[idx] = ext.into();
        count += 1;
    }
    out.truncate(count);
    Ok(out)
}

/// Generate extension padding data.
///
/// Returns the number of bytes written.
///
/// Upstream C: src/extensions.c:opus_packet_extensions_generate
#[cfg(feature = "internals")]
pub fn generate_extensions(
    output: &mut [u8],
    extensions: &[ExtensionData],
    nb_frames: usize,
    fill: Fill,
) -> Result<usize, Error> {
    let len = output.len();
    write_extensions(Some(output), len, extensions, nb_frames, fill)
}

/// Whether an extension of 32 or more codes the length of its payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PayloadLength {
    Coded,
    /// The payload ends with the padding.
    Implied,
}

#[derive(derive_more::Debug)]
struct ExtensionWriter<'a> {
    #[debug(skip)]
    out: Option<&'a mut [u8]>,
    len: usize,
    pos: usize,
}

impl<'a> ExtensionWriter<'a> {
    /// Construct a writer of at most `len` bytes over an optional output buffer.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn new(out: Option<&'a mut [u8]>, len: usize) -> Self {
        Self { out, len, pos: 0 }
    }

    /// Return the number of bytes emitted so far.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn pos(&self) -> usize {
        self.pos
    }

    /// Write a single byte and advance the output cursor.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn put(&mut self, byte: u8) -> Result<(), Error> {
        if self.pos >= self.len {
            return Err(Error::BufferTooSmall);
        }
        if let Some(buf) = self.out.as_deref_mut() {
            buf[self.pos] = byte;
        }
        self.pos += 1;
        Ok(())
    }

    /// Write a byte slice and advance the output cursor.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn put_slice(&mut self, data: &[u8]) -> Result<(), Error> {
        if self.len.saturating_sub(self.pos) < data.len() {
            return Err(Error::BufferTooSmall);
        }
        if let Some(buf) = self.out.as_deref_mut() {
            buf[self.pos..self.pos + data.len()].copy_from_slice(data);
        }
        self.pos += data.len();
        Ok(())
    }

    /// Emit only the payload bytes for one extension.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn put_payload<D: AsRef<[u8]>>(
        &mut self,
        ext: &ExtensionData<D>,
        length: PayloadLength,
    ) -> Result<(), Error> {
        debug_assert!((EXTENSION_ID_MIN..=127).contains(&ext.id));
        let data = ext.data.as_ref();
        if ext.id < 32 {
            if data.len() > 1 {
                return Err(Error::BadArg);
            }
            if let Some(first) = data.first() {
                self.put(*first)?;
            }
        } else {
            if length == PayloadLength::Coded {
                for _ in 0..data.len() / 255 {
                    self.put(255)?;
                }
                self.put((data.len() % 255) as u8)?;
            }
            self.put_slice(data)?;
        }
        Ok(())
    }

    /// Emit one extension header and payload.
    ///
    /// Upstream C: src/extensions.c:opus_packet_extensions_generate
    fn put_extension<D: AsRef<[u8]>>(
        &mut self,
        ext: &ExtensionData<D>,
        length: PayloadLength,
    ) -> Result<(), Error> {
        debug_assert!((EXTENSION_ID_MIN..=127).contains(&ext.id));
        let l = if ext.id < 32 {
            !ext.data.as_ref().is_empty()
        } else {
            length == PayloadLength::Coded
        };
        self.put((ext.id << 1) | u8::from(l))?;
        self.put_payload(ext, length)
    }
}

/// Writes `extensions` to `out` in at most `len` bytes, and returns their size.
///
/// Without `out`, it only computes the size, and leaves out the padding of [`Fill::Length`].
///
/// Upstream C: `src/extensions.c:opus_packet_extensions_generate`.
pub(crate) fn write_extensions<D: AsRef<[u8]>>(
    out: Option<&mut [u8]>,
    len: usize,
    extensions: &[ExtensionData<D>],
    nb_frames: usize,
    fill: Fill,
) -> Result<usize, Error> {
    if nb_frames > MAX_FRAMES {
        return Err(Error::BadArg);
    }

    let nb_extensions = extensions.len();
    let mut writer = ExtensionWriter::new(out, len);

    let mut frame_min_idx = [0; MAX_FRAMES];
    let mut frame_max_idx = [0; MAX_FRAMES];
    let mut frame_repeat_idx = [0; MAX_FRAMES];

    // The index range of each frame keeps the loops short if the extensions are in frame order.
    frame_min_idx[..nb_frames].fill(nb_extensions);
    for (idx, ext) in extensions.iter().enumerate() {
        let frame = ext.frame;
        if frame >= nb_frames {
            return Err(Error::BadArg);
        }
        if !(EXTENSION_ID_MIN..=127).contains(&ext.id) {
            return Err(Error::BadArg);
        }
        frame_min_idx[frame] = frame_min_idx[frame].min(idx);
        frame_max_idx[frame] = frame_max_idx[frame].max(idx + 1);
    }
    frame_repeat_idx[..nb_frames].copy_from_slice(&frame_min_idx[..nb_frames]);

    let mut curr_frame = 0;
    let mut written = 0;

    for f in 0..nb_frames {
        let mut repeat_count = 0;
        let mut last_long_idx = None;

        if f + 1 < nb_frames {
            let mut i = frame_min_idx[f];
            while i < frame_max_idx[f] {
                let ext_i = &extensions[i];
                if ext_i.frame == f {
                    let mut g = f + 1;
                    while g < nb_frames {
                        if frame_repeat_idx[g] >= frame_max_idx[g] {
                            break;
                        }
                        let candidate = &extensions[frame_repeat_idx[g]];
                        debug_assert_eq!(candidate.frame, g);
                        if candidate.id != ext_i.id {
                            break;
                        }
                        if candidate.id < 32
                            && candidate.data.as_ref().len() != ext_i.data.as_ref().len()
                        {
                            break;
                        }
                        g += 1;
                    }
                    if g < nb_frames {
                        break;
                    }
                    // The last long extension needs no length if nothing follows it.
                    if ext_i.id >= 32 {
                        last_long_idx = Some(frame_repeat_idx[nb_frames - 1]);
                    }

                    // A repeat can enlarge the output only if a payload of 255 bytes or more is
                    // then no longer the last one, and so needs a length. This is not checked.
                    for g in f + 1..nb_frames {
                        let mut j = frame_repeat_idx[g] + 1;
                        while j < frame_max_idx[g] && extensions[j].frame != g {
                            j += 1;
                        }
                        frame_repeat_idx[g] = j;
                    }

                    repeat_count += 1;
                    frame_repeat_idx[f] = i;
                }
                i += 1;
            }
        }

        let mut i = frame_min_idx[f];
        while i < frame_max_idx[f] {
            if extensions[i].frame == f {
                if f != curr_frame {
                    let diff = f - curr_frame;
                    if diff == 1 {
                        writer.put(0x02)?;
                    } else {
                        writer.put(0x03)?;
                        writer.put(diff as u8)?;
                    }
                    curr_frame = f;
                }

                let ext = &extensions[i];
                let length = if written == nb_extensions - 1 {
                    PayloadLength::Implied
                } else {
                    PayloadLength::Coded
                };
                writer.put_extension(ext, length)?;
                written += 1;

                if repeat_count > 0 && frame_repeat_idx[f] == i {
                    let nb_repeated = repeat_count * (nb_frames - (f + 1));
                    let last = written + nb_repeated == nb_extensions
                        || (last_long_idx.is_none() && i + 1 >= frame_max_idx[f]);
                    writer.put(0x04 + u8::from(!last))?;

                    for g in f + 1..nb_frames {
                        let mut j = frame_min_idx[g];
                        while j < frame_repeat_idx[g] {
                            if extensions[j].frame == g {
                                let ext = &extensions[j];
                                let length = if last && last_long_idx == Some(j) {
                                    PayloadLength::Implied
                                } else {
                                    PayloadLength::Coded
                                };
                                writer.put_payload(ext, length)?;
                                written += 1;
                            }
                            j += 1;
                        }
                        frame_min_idx[g] = j;
                    }
                    if last {
                        curr_frame += 1;
                    }
                }
            }
            i += 1;
        }
    }

    debug_assert_eq!(written, nb_extensions);
    if fill == Fill::Length
        && let Some(buf) = writer.out.as_deref_mut()
        && writer.pos < buf.len()
    {
        // Zeros at the end could need a length for the last long extension.
        let padding = buf.len() - writer.pos;
        buf.copy_within(0..writer.pos, padding);
        for byte in &mut buf[..padding] {
            *byte = 0x01;
        }
        writer.pos += padding;
    }

    Ok(writer.pos())
}

/// Splits the payload of the extension with the first byte `id_byte` off the front of `data`, or
/// returns `None` if it is malformed.
///
/// `trailing_short_len` is the number of bytes kept behind a long extension without a length. The
/// payloads after a repeat indicator stay in `data`.
///
/// Upstream C: src/extensions.c:skip_extension_payload
fn split_off_payload<'a>(
    data: &mut &'a [u8],
    id_byte: u8,
    trailing_short_len: usize,
) -> Option<&'a [u8]> {
    let id = id_byte >> 1;
    let l = id_byte & 1;
    let len = if (id == 0 && l == 1) || id == EXTENSION_ID_REPEAT {
        0
    } else if id > 0 && id < 32 {
        usize::from(l)
    } else if l == 0 {
        data.len().checked_sub(trailing_short_len)?
    } else {
        let mut len = 0;
        loop {
            let lacing = *data.split_off_first()?;
            len += usize::from(lacing);
            if len > data.len() {
                return None;
            }
            if lacing != 255 {
                break;
            }
        }
        len
    };
    data.split_off(..len)
}

/// Stateful iterator over extensions in Opus packet padding.
///
/// Supports the "Repeat These Extensions" (RTE, ID=2) mechanism for
/// multi-frame packets.
///
/// Upstream C: src/opus_private.h:OpusExtensionIterator
#[derive(Clone, derive_more::Debug)]
pub(crate) struct ExtensionIterator<'a> {
    /// The unread padding, or `None` after a malformed extension.
    #[debug(skip)]
    rest: Option<&'a [u8]>,
    /// The padding from the start of the repeated extensions. An RTE cuts it off at its ID byte.
    #[debug(skip)]
    repeat: &'a [u8],
    /// The number of bytes after the last long extension in `repeat`.
    after_last_long: Option<usize>,
    /// The unread part of `repeat` in the current repeated frame.
    #[debug(skip)]
    src: &'a [u8],
    /// The payload bytes of the short extensions after the last long one.
    trailing_short_len: usize,
    /// Total number of frames in the packet.
    nb_frames: usize,
    /// Current frame index.
    curr_frame: usize,
    /// Frame index during repeat iteration (0 = not repeating).
    repeat_frame: usize,
    /// Whether extensions follow the repeated ones, as the L bit of the RTE codes it.
    repeat_l: bool,
}

impl<'a> ExtensionIterator<'a> {
    /// Create a new extension iterator over the given padding data.
    ///
    /// Upstream C: src/extensions.c:opus_extension_iterator_init
    #[must_use]
    pub(crate) fn new(data: &'a [u8], nb_frames: usize) -> Self {
        debug_assert!(nb_frames <= MAX_FRAMES);
        ExtensionIterator {
            rest: Some(data),
            repeat: data,
            after_last_long: None,
            src: &[],
            trailing_short_len: 0,
            nb_frames,
            curr_frame: 0,
            repeat_frame: 0,
            repeat_l: false,
        }
    }

    /// Return the next repeated extension, or `None` if repeat is finished.
    ///
    /// Upstream C: src/extensions.c:opus_extension_iterator_next_repeat
    fn next_repeat(&mut self) -> Result<Option<ExtensionData<&'a [u8]>>, Error> {
        debug_assert!(self.repeat_frame > 0);
        // A malformed extension leaves `rest` at `None`, so every later call fails as well.
        let mut rest = self.rest.take().ok_or(Error::InvalidPacket)?;
        while self.repeat_frame < self.nb_frames {
            while let Some(&repeat_id_byte) = self.src.split_off_first() {
                // These extensions were read once already, so this does not fail.
                split_off_payload(&mut self.src, repeat_id_byte, 0).ok_or(Error::InvalidPacket)?;

                // Don't repeat padding or frame separators with a 0 increment
                if repeat_id_byte <= 3 {
                    continue;
                }

                // If RTE had L==0 and this is the last repeated long extension
                // in the last frame, force L=0.
                let is_last = !self.repeat_l
                    && self.repeat_frame + 1 >= self.nb_frames
                    && self.after_last_long == Some(self.src.len());
                let id_byte = if is_last {
                    repeat_id_byte & !1
                } else {
                    repeat_id_byte
                };
                let data = split_off_payload(&mut rest, id_byte, self.trailing_short_len)
                    .ok_or(Error::InvalidPacket)?;
                self.rest = Some(rest);
                return Ok(Some(ExtensionData {
                    id: id_byte >> 1,
                    frame: self.repeat_frame,
                    data,
                }));
            }
            // Finished repeating extensions for this frame
            self.src = self.repeat;
            self.repeat_frame += 1;
        }

        // Finished repeating entirely
        self.repeat = rest;
        self.after_last_long = None;

        // Without the L bit, any data left belongs to the next frame.
        if !self.repeat_l {
            self.curr_frame += 1;
            if self.curr_frame >= self.nb_frames {
                rest = &[];
            }
        }
        self.rest = Some(rest);
        self.repeat_frame = 0;
        Ok(None)
    }

    /// Return the next extension.
    ///
    /// Returns `Ok(Some(ext))` for each extension found (excluding real padding,
    /// frame separators, and repeat indicators),
    /// `Ok(None)` when iteration is complete,
    /// or `Err(Error::InvalidPacket)` on parse error.
    ///
    /// Upstream C: src/extensions.c:opus_extension_iterator_next
    pub(crate) fn next(&mut self) -> Result<Option<ExtensionData<&'a [u8]>>, Error> {
        if self.rest.is_none() {
            return Err(Error::InvalidPacket);
        }
        // If we're in the middle of repeating extensions
        if self.repeat_frame > 0 {
            let ret = self.next_repeat()?;
            if ret.is_some() {
                return Ok(ret);
            }
        }
        if self.curr_frame >= self.nb_frames {
            return Ok(None);
        }

        loop {
            // A malformed extension leaves `rest` at `None`, so every later call fails as well.
            let unread = self.rest.take().ok_or(Error::InvalidPacket)?;
            let mut rest = unread;
            let Some(&id_byte) = rest.split_off_first() else {
                self.rest = Some(rest);
                return Ok(None);
            };
            let id = id_byte >> 1;
            let data = split_off_payload(&mut rest, id_byte, 0).ok_or(Error::InvalidPacket)?;

            if id == 1 {
                // A frame separator without a payload moves on by a single frame.
                let inc = data.first().map_or(1, |&inc| usize::from(inc));
                if inc != 0 {
                    self.curr_frame += inc;
                    if self.curr_frame >= self.nb_frames {
                        return Err(Error::InvalidPacket);
                    }
                    self.repeat = rest;
                    self.after_last_long = None;
                    self.trailing_short_len = 0;
                }
                self.rest = Some(rest);
            } else if id == EXTENSION_ID_REPEAT {
                // Repeat These Extensions
                self.rest = Some(rest);
                self.repeat_l = id_byte & 1 != 0;
                self.repeat_frame = self.curr_frame + 1;
                self.repeat = &self.repeat[..self.repeat.len() - unread.len()];
                self.after_last_long = self.after_last_long.map(|len| len - unread.len());
                self.src = self.repeat;
                let ret = self.next_repeat()?;
                if ret.is_some() {
                    return Ok(ret);
                }
            } else {
                self.rest = Some(rest);
                if id > EXTENSION_ID_REPEAT {
                    // Track last long extension position
                    if id >= 32 {
                        self.after_last_long = Some(rest.len());
                        self.trailing_short_len = 0;
                    } else {
                        self.trailing_short_len += data.len();
                    }
                    return Ok(Some(ExtensionData {
                        id,
                        frame: self.curr_frame,
                        data,
                    }));
                }
            }
        }
    }

    /// Find the next extension with the given ID.
    ///
    /// Upstream C: src/extensions.c:opus_extension_iterator_find
    #[cfg(any(feature = "qext", feature = "dred"))]
    pub(crate) fn find(&mut self, target_id: u8) -> Result<Option<ExtensionData<&'a [u8]>>, Error> {
        loop {
            match self.next()? {
                None => return Ok(None),
                Some(ext) if ext.id == target_id => return Ok(Some(ext)),
                Some(_) => continue,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iterator_stays_failed_after_a_malformed_repeated_extension() {
        let padding = [0xf9, 0x01, 0xaa, 0x04, 0x05, 0xbb];
        let mut iter = ExtensionIterator::new(&padding, 3);
        assert_eq!(iter.next().map(|e| e.map(|e| e.frame)), Ok(Some(0)));
        assert!(matches!(iter.next(), Err(Error::InvalidPacket)));
        assert!(matches!(iter.next(), Err(Error::InvalidPacket)));
    }

    // The coded length is 2^32 + 254, so a 32-bit sum compared only at its end would accept it.
    #[test]
    fn iterator_rejects_a_payload_length_above_32_bits() {
        let mut padding = vec![255; 1 + 16_843_010];
        padding[0] = 33 << 1 | 1;
        padding.resize(padding.len() + 1 + 300, 0);
        let mut iter = ExtensionIterator::new(&padding, 1);
        assert!(matches!(iter.next(), Err(Error::InvalidPacket)));
    }
}
