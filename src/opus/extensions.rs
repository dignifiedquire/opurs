//! Opus packet extension parsing and generation.
//!
//! Extensions are carried in the padding area of Opus packets. Each extension
//! has an ID from 3 to 127, a frame number, and variable-length data. ID 0 is
//! real padding, ID 1 separates the frames, and ID 2 is "Repeat These
//! Extensions". Due to the extension repetition mechanism, extensions are not
//! necessarily in frame order.
// Upstream C: `src/extensions.c`

#[cfg(any(feature = "__internals", test))]
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "__internals")]
use crate::opus::repacketizer::Fill;
use crate::{error::Error, opus::packet::MAX_FRAMES};

/// Extension ID 2: "Repeat These Extensions" indicator.
// Upstream C: src/extensions.c:opus_extension_iterator_next
const EXTENSION_ID_REPEAT: u8 = 2;

/// Minimum valid user extension ID.
// Upstream C: src/extensions.c:opus_packet_extensions_generate
const EXTENSION_ID_MIN: u8 = 3;

/// The most frames the encoder joins in a packet, six of 20 ms.
const MAX_ENCODED_FRAMES: usize = 6;

/// Extension data associated with a specific frame in an Opus packet.
///
/// The payload is owned by default, and `ExtensionData<&[u8]>` borrows it.
// Upstream C: src/opus_private.h:opus_extension_data
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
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

/// An extension of an Opus frame, carried in the padding of its packet.
///
/// The Opus padding mechanism provides a safe way to extend the Opus codec while
/// preserving interoperability and without having to transmit any extra packets.
/// A decoder ignores any extension it does not support.
///
/// The ID says what an extension is, and how much data it can have:
///
/// | ID | Extensions | Data |
/// |---|---|---|
/// | 3 to 31 | Short extensions, unassigned | 0 or 1 byte |
/// | 32 to 119 | Long extensions, unassigned | An arbitrary number of bytes |
/// | 120 to 126 | Long extensions, experimental | An arbitrary number of bytes |
/// | 127 | Reserved for future extensions to the extension mechanism | An arbitrary number of bytes |
///
/// Short extensions without data operate as flags, and count only once per frame.
///
/// libopus uses ID 124 for the quality extension and ID 126 for DRED. For an
/// experiment of your own, take another experimental ID. It is recommended to
/// start the data with a two-byte prefix, an experiment number and a version
/// number.
///
/// The format is defined in
/// [draft-ietf-mlcodec-opus-extension](https://datatracker.ietf.org/doc/draft-ietf-mlcodec-opus-extension/).
///
/// [`Packet::extensions`](crate::packet::Packet::extensions) reads extensions, and
/// [`add_extensions`](crate::packet::add_extensions) writes them.
// Upstream C: src/opus_private.h:opus_extension_data
#[derive(Clone, Copy, derive_more::Debug, Eq, Hash, PartialEq)]
#[debug("Extension {{ id: {}, frame: {}, data: {:?} }}", _0.id, _0.frame, _0.data)]
pub struct Extension<'a>(pub(crate) ExtensionData<&'a [u8]>);

impl<'a> Extension<'a> {
    /// Creates an extension with the ID `id` for the frame `frame` of a packet.
    ///
    /// The first frame of a packet has index 0.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if `id` is not from 3 to 127, or if a short extension
    /// has more than 1 byte of data. The IDs 0, 1 and 2 control the parsing of the
    /// others.
    pub fn new(id: u8, frame: usize, data: &'a [u8]) -> Result<Self, Error> {
        let is_short = id < 32;
        if !(EXTENSION_ID_MIN..=127).contains(&id) || is_short && data.len() > 1 {
            return Err(Error::BadArg);
        }
        Ok(Self(ExtensionData { id, frame, data }))
    }

    /// Returns the ID, from 3 to 127.
    #[must_use]
    pub fn id(&self) -> u8 {
        self.0.id
    }

    /// Returns the index of the frame in its packet.
    #[must_use]
    pub fn frame(&self) -> usize {
        self.0.frame
    }

    /// Returns the data, with at most 1 byte for an ID below 32.
    #[must_use]
    pub fn data(&self) -> &'a [u8] {
        self.0.data
    }
}

/// Counts the number of extensions.
///
/// The count excludes real padding, separators, and repeat indicators, but
/// includes the repeated extensions. It ends at the first malformed extension.
// Upstream C: src/extensions.c:opus_packet_extensions_count
#[cfg(feature = "__internals")]
#[must_use]
pub fn count_extensions(data: &[u8], nb_frames: usize) -> usize {
    let mut iter = ExtensionIterator::new(data, nb_frames);
    let mut count = 0;
    while let Ok(Some(_)) = iter.next() {
        count += 1;
    }
    count
}

/// Counts the number of extensions for each frame, and returns their sum.
///
/// The counts exclude real padding, separators, and repeat indicators, but
/// include the repeated extensions. They end at the first malformed extension.
/// `nb_frame_exts` has an entry for each frame.
// Upstream C: src/extensions.c:opus_packet_extensions_count_ext
#[cfg(feature = "__internals")]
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

/// Extracts extensions from Opus padding in bitstream order.
///
/// This excludes real padding, separators, and repeat indicators, but includes
/// the repeated extensions. Due to the extension repetition mechanism,
/// extensions are not necessarily returned in frame order.
// Upstream C: src/extensions.c:opus_packet_extensions_parse
#[cfg(feature = "__internals")]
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

/// Extracts extensions from Opus padding in frame order.
///
/// This excludes real padding, separators, and repeat indicators, but includes
/// the repeated extensions. `nb_frame_exts` must be filled with the output of
/// [`count_extensions_per_frame`].
// Upstream C: src/extensions.c:opus_packet_extensions_parse_ext
#[cfg(feature = "__internals")]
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

/// Generates extension padding data, and returns the number of bytes written.
///
/// # Errors
///
/// Returns [`Error::BadArg`] if `nb_frames` is zero or above 48, or if an
/// extension is invalid, and [`Error::BufferTooSmall`] if the extensions do not
/// fit in `output`.
// Upstream C: src/extensions.c:opus_packet_extensions_generate
#[cfg(feature = "__internals")]
pub fn generate_extensions(
    output: &mut [u8],
    extensions: &[ExtensionData],
    nb_frames: usize,
    fill: Fill,
) -> Result<usize, Error> {
    let len = write_extensions(output, extensions, [], nb_frames)?;
    if fill == Fill::Extensions {
        return Ok(len);
    }
    // Zeros at the end would need a length for a last long extension, and it may not fit.
    let padding = output.len() - len;
    output.copy_within(..len, padding);
    output[..padding].fill(0x01);
    Ok(output.len())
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
    out: &'a mut [u8],
    pos: usize,
}

impl ExtensionWriter<'_> {
    /// Writes a single byte and advances the output cursor.
    // Upstream C: src/extensions.c:write_extension
    fn put(&mut self, byte: u8) -> Result<(), Error> {
        *self.out.get_mut(self.pos).ok_or(Error::BufferTooSmall)? = byte;
        self.pos += 1;
        Ok(())
    }

    /// Writes a byte slice and advances the output cursor.
    // Upstream C: src/extensions.c:write_extension_payload
    fn put_slice(&mut self, data: &[u8]) -> Result<(), Error> {
        self.out
            .get_mut(self.pos..self.pos + data.len())
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(data);
        self.pos += data.len();
        Ok(())
    }

    /// Writes the payload of an extension, after its length if that is coded.
    // Upstream C: src/extensions.c:write_extension_payload
    fn put_payload(
        &mut self,
        ext: ExtensionData<&[u8]>,
        length: PayloadLength,
    ) -> Result<(), Error> {
        debug_assert!((EXTENSION_ID_MIN..=127).contains(&ext.id));
        let data = ext.data;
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

    /// Writes the ID byte and the payload of an extension.
    // Upstream C: src/extensions.c:write_extension
    fn put_extension(
        &mut self,
        ext: ExtensionData<&[u8]>,
        length: PayloadLength,
    ) -> Result<(), Error> {
        debug_assert!((EXTENSION_ID_MIN..=127).contains(&ext.id));
        let l = if ext.id < 32 {
            !ext.data.is_empty()
        } else {
            length == PayloadLength::Coded
        };
        self.put((ext.id << 1) | u8::from(l))?;
        self.put_payload(ext, length)
    }
}

/// The extensions of a queued packet for a range of frames of a new packet.
// Upstream C: src/opus_private.h:opus_ext_iterator_range
#[derive(Debug)]
pub(crate) struct ExtensionRange<'a> {
    /// The extensions of the queued packet up to the end of the range.
    pub(crate) iter: ExtensionIterator<'a>,
    /// The first frame of the range in the queued packet.
    pub(crate) begin: usize,
    /// The first frame of the range in the new packet.
    pub(crate) output: usize,
}

/// A cursor used to bundle the iterator state for a single frame of a new packet.
// Upstream C: src/extensions.c:OpusExtensionCursor
#[derive(Clone, Debug)]
struct ExtensionCursor<'a, D> {
    frame: usize,
    /// The next extension of the frame.
    next: Option<ExtensionData<&'a [u8]>>,
    /// The rest of the caller's extensions for all frames.
    extensions: &'a [ExtensionData<D>],
    /// The first extension of the frame in the queued packet, unless `next` has reached it.
    first: Option<ExtensionData<&'a [u8]>>,
    /// The queued packet after `first`, up to the end of the frame's extensions.
    iter: Option<ExtensionIterator<'a>>,
    /// The number of the frame's extensions left in `iter`.
    iter_len: usize,
}

impl<'a, D: AsRef<[u8]>> ExtensionCursor<'a, D> {
    const EMPTY: Self = Self {
        frame: 0,
        next: None,
        extensions: &[],
        first: None,
        iter: None,
        iter_len: 0,
    };

    /// Adds an extension of the frame in a queued packet, where `iter` has just returned `ext`.
    fn append(&mut self, ext: ExtensionData<&'a [u8]>, iter: &ExtensionIterator<'a>) {
        if self.iter.is_some() {
            self.iter_len += 1;
            return;
        }
        let mut iter = iter.clone();
        iter.set_frame_max(ext.frame + 1);
        self.iter = Some(iter);
        if self.next.is_none() {
            self.next = Some(ext);
        } else {
            self.first = Some(ext);
        }
    }

    /// Advances the cursor to the next extension from its frame, and returns the one before it.
    // Upstream C: src/extensions.c:opus_ext_cursor_advance
    fn advance(&mut self) -> Option<ExtensionData<&'a [u8]>> {
        let current = self.next.take();
        if let Some(index) = self
            .extensions
            .iter()
            .position(|ext| ext.frame == self.frame)
        {
            let ext = &self.extensions[index];
            self.extensions = &self.extensions[index + 1..];
            self.next = Some(ExtensionData {
                id: ext.id,
                frame: ext.frame,
                data: ext.data.as_ref(),
            });
        } else if let Some(first) = self.first.take() {
            self.next = Some(first);
        } else if let Some(iter) = self.iter.as_mut().filter(|_| self.iter_len > 0) {
            // The end of the padding can be far behind the last extension of the frame.
            self.iter_len -= 1;
            // The packet was read to its end once already, so this does not fail.
            while let Ok(Some(ext)) = iter.next() {
                if ext.frame + 1 == iter.frame_max {
                    self.next = Some(ext);
                    break;
                }
            }
        }
        current
    }
}

/// Returns whether a repeat of `ext` can code `later`.
// Upstream C: src/extensions.c:opus_packet_extensions_generate_from_iterators
fn can_repeat(ext: ExtensionData<&[u8]>, later: ExtensionData<&[u8]>) -> bool {
    ext.id == later.id && (ext.id >= 32 || ext.data.len() == later.data.len())
}

/// Generates a new encoded extension representation from `extensions` and `ranges`.
///
/// Each range can specify a sub-range of the frames of a queued packet, and the
/// first frame of the output for it. The corresponding output frame ranges must
/// be in order and must not overlap.
///
/// `nb_frames` is the number of frames of the new packet. Returns the number of
/// bytes written. A malformed extension in a range is an error before the first
/// byte is written.
// Upstream C: src/extensions.c:opus_packet_extensions_generate_from_iterators
pub(crate) fn write_extensions<'a, D: AsRef<[u8]> + Clone>(
    out: &mut [u8],
    extensions: &'a [ExtensionData<D>],
    ranges: impl IntoIterator<Item = ExtensionRange<'a>>,
    nb_frames: usize,
) -> Result<usize, Error> {
    if !(1..=MAX_FRAMES).contains(&nb_frames) {
        return Err(Error::BadArg);
    }
    if nb_frames <= MAX_ENCODED_FRAMES {
        write_frames::<_, MAX_ENCODED_FRAMES>(out, extensions, ranges, nb_frames)
    } else {
        write_frames::<_, MAX_FRAMES>(out, extensions, ranges, nb_frames)
    }
}

/// Implements [`write_extensions`] for packets of at most `N` frames.
///
/// The stack holds two cursors of about 200 bytes for each of the `N` frames.
// Upstream C: src/extensions.c:opus_packet_extensions_generate_from_iterators
#[inline(never)] // Keeps the cursors off the stack of packets without extensions.
fn write_frames<'a, D: AsRef<[u8]> + Clone, const N: usize>(
    out: &mut [u8],
    extensions: &'a [ExtensionData<D>],
    ranges: impl IntoIterator<Item = ExtensionRange<'a>>,
    nb_frames: usize,
) -> Result<usize, Error> {
    if extensions
        .iter()
        .any(|ext| ext.frame >= nb_frames || !(EXTENSION_ID_MIN..=127).contains(&ext.id))
    {
        return Err(Error::BadArg);
    }

    // `array::from_fn` and `clone` would take the stack of a third array.
    let mut cursors = [ExtensionCursor::EMPTY; N];
    for (frame, cursor) in cursors[..nb_frames].iter_mut().enumerate() {
        cursor.frame = frame;
        cursor.extensions = extensions;
        cursor.advance();
    }
    let mut nb_extensions = extensions.len();
    let mut prev_end = 0;
    for ExtensionRange {
        mut iter,
        begin,
        output,
    } in ranges
    {
        if output < prev_end || begin >= iter.frame_max {
            return Err(Error::BadArg);
        }
        prev_end = output + iter.frame_max - begin;
        if prev_end > nb_frames {
            return Err(Error::BadArg);
        }
        while let Some(ext) = iter.next()? {
            if ext.frame < begin {
                continue;
            }
            nb_extensions += 1;
            cursors[output + ext.frame - begin].append(ext, &iter);
        }
    }
    let mut ahead = [ExtensionCursor::EMPTY; N];
    ahead.clone_from(&cursors);

    let mut writer = ExtensionWriter { out, pos: 0 };
    let mut curr_frame = 0;
    let mut written = 0;
    for f in 0..nb_frames {
        // Count the extensions that repeat in every later frame.
        //
        // A repeat can enlarge the output only if a payload of 255 bytes or more is then no longer
        // the last one, and so needs a length. This is not checked.
        let mut repeat_count = 0;
        // The last long extension needs no length if nothing follows it.
        let mut last_long = None;
        while f + 1 < nb_frames
            && let Some(ext) = ahead[f].next
            && ahead[f + 1..nb_frames]
                .iter()
                .all(|later| later.next.is_some_and(|later| can_repeat(ext, later)))
        {
            if ext.id >= 32 {
                last_long = Some(repeat_count);
            }
            for cursor in &mut ahead[f..nb_frames] {
                cursor.advance();
            }
            repeat_count += 1;
        }

        let mut frame_written = 0;
        while let Some(ext) = cursors[f].advance() {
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

            let length = if written + 1 == nb_extensions {
                PayloadLength::Implied
            } else {
                PayloadLength::Coded
            };
            writer.put_extension(ext, length)?;
            written += 1;
            frame_written += 1;

            if frame_written == repeat_count {
                let nb_repeated = repeat_count * (nb_frames - (f + 1));
                let last = written + nb_repeated == nb_extensions
                    || (last_long.is_none() && cursors[f].next.is_none());
                writer.put(0x04 + u8::from(!last))?;

                for (g, cursor) in cursors[..nb_frames].iter_mut().enumerate().skip(f + 1) {
                    for index in 0..repeat_count {
                        let Some(ext) = cursor.advance() else { break };
                        let length = if last && g + 1 == nb_frames && last_long == Some(index) {
                            PayloadLength::Implied
                        } else {
                            PayloadLength::Coded
                        };
                        writer.put_payload(ext, length)?;
                        written += 1;
                    }
                }
                if last {
                    curr_frame += 1;
                }
            }
        }
    }
    debug_assert_eq!(written, nb_extensions);
    Ok(writer.pos)
}

/// Advances `data` from an extension payload to the next extension, and returns the payload.
///
/// `data` excludes the initial ID byte, which is `id_byte`. A "Repeat These
/// Extensions" extension (ID 2) does not advance past the repeated extension
/// payloads. That requires higher-level logic. `trailing_short_len` is the
/// number of bytes kept behind a long extension without a length. Returns
/// `None` if the extension is malformed.
// Upstream C: src/extensions.c:skip_extension_payload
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

/// The IDs of short extensions without a payload.
#[derive(Clone, Copy, Debug, Default)]
struct EmptyShortIds(u32);

impl EmptyShortIds {
    /// Adds `id`, and returns whether it is new.
    fn insert(&mut self, id: u8) -> bool {
        let bit = 1 << id;
        let is_new = self.0 & bit == 0;
        self.0 |= bit;
        is_new
    }
}

/// Iterator over the extensions in the padding of an Opus packet.
///
/// Supports the "Repeat These Extensions" (RTE, ID 2) mechanism for multi-frame
/// packets.
// Upstream C: src/opus_private.h:OpusExtensionIterator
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
    /// How many payload bytes follow the last long extension.
    trailing_short_len: usize,
    /// The extensions the current frame has already.
    curr_empty: EmptyShortIds,
    /// The extensions the current repeated frame has already.
    repeat_empty: EmptyShortIds,
    /// The extensions that finished repeats gave every later frame.
    future_empty: EmptyShortIds,
    /// Total number of frames in the packet.
    nb_frames: usize,
    /// The iterator does not return any extensions for frames of this index or larger.
    frame_max: usize,
    /// Current frame index.
    curr_frame: usize,
    /// Frame index during repeat iteration (0 = not repeating).
    repeat_frame: usize,
    /// The L bit of the RTE.
    ///
    /// If it is not set, the last repeated long extension in the last frame has
    /// no length, and the extensions after the repeated ones start in the next
    /// frame.
    repeat_l: bool,
}

impl<'a> ExtensionIterator<'a> {
    /// Creates a new extension iterator over the given padding data.
    // Upstream C: src/extensions.c:opus_extension_iterator_init
    #[must_use]
    pub(crate) fn new(data: &'a [u8], nb_frames: usize) -> Self {
        debug_assert!(nb_frames <= MAX_FRAMES);
        ExtensionIterator {
            rest: Some(data),
            repeat: data,
            after_last_long: None,
            src: &[],
            trailing_short_len: 0,
            curr_empty: EmptyShortIds::default(),
            repeat_empty: EmptyShortIds::default(),
            future_empty: EmptyShortIds::default(),
            nb_frames,
            frame_max: nb_frames,
            curr_frame: 0,
            repeat_frame: 0,
            repeat_l: false,
        }
    }

    /// Tells the iterator not to return any extensions for frames of index `frame_max` or larger.
    ///
    /// This can allow it to stop iterating early if these extensions are not
    /// needed.
    // Upstream C: src/extensions.c:opus_extension_iterator_set_frame_max
    pub(crate) fn set_frame_max(&mut self, frame_max: usize) {
        self.frame_max = frame_max.min(self.nb_frames);
    }

    /// Returns the next repeated extension, or `None` if we have finished repeating extensions.
    // Upstream C: src/extensions.c:opus_extension_iterator_next_repeat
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
                // Ignore multiple instances of the same short zero-byte extension per frame.
                if repeat_id_byte < 64
                    && repeat_id_byte & 1 == 0
                    && !self.repeat_empty.insert(repeat_id_byte >> 1)
                {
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
                if self.repeat_frame >= self.frame_max {
                    continue;
                }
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
            self.repeat_empty = self.future_empty;
        }

        // Finished repeating entirely
        self.repeat = rest;
        self.after_last_long = None;

        // Without the L bit, any data left belongs to the next frame.
        if !self.repeat_l {
            self.curr_frame += 1;
            // Ignore additional padding if we have reached frame_max.
            if self.curr_frame >= self.frame_max {
                rest = &[];
            }
        }
        self.rest = Some(rest);
        self.repeat_frame = 0;
        self.future_empty = self.curr_empty;
        Ok(None)
    }

    /// Returns the next extension in bitstream order, or `None` after the last one.
    ///
    /// This excludes real padding, separators, and repeat indicators, but
    /// includes the repeated extensions. Due to the extension repetition
    /// mechanism, extensions are not necessarily returned in frame order. After
    /// a malformed extension, every later call returns [`Error::InvalidPacket`]
    /// too.
    // Upstream C: src/extensions.c:opus_extension_iterator_next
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
        if self.curr_frame >= self.frame_max {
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
                    if self.curr_frame >= self.frame_max {
                        rest = &[];
                    }
                    self.repeat = rest;
                    self.after_last_long = None;
                    self.curr_empty = self.future_empty;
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
                self.repeat_empty = self.future_empty;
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
                    } else if data.is_empty() {
                        // Ignore multiple instances of the same short zero-byte extension per frame.
                        if !self.curr_empty.insert(id) {
                            continue;
                        }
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

    /// Finds the next extension with the given ID.
    // Upstream C: src/extensions.c:opus_extension_iterator_find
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
    use core::{array, ops::Range};

    use rand_core::Rng;

    use super::*;
    use crate::test_rng::TestRng;

    /// Returns `frames` of a packet for the frames of a new packet from `output` on.
    fn select(
        padding: &[u8],
        nb_frames: usize,
        frames: Range<usize>,
        output: usize,
    ) -> ExtensionRange<'_> {
        let mut iter = ExtensionIterator::new(padding, nb_frames);
        iter.set_frame_max(frames.end);
        ExtensionRange {
            iter,
            begin: frames.start,
            output,
        }
    }

    fn write_ranges<'a>(
        ranges: impl IntoIterator<Item = ExtensionRange<'a>>,
        nb_frames: usize,
    ) -> Result<Vec<u8>, Error> {
        let mut out = vec![0; 201 * MAX_FRAMES];
        let len = write_extensions::<Vec<u8>>(&mut out, &[], ranges, nb_frames)?;
        out.truncate(len);
        Ok(out)
    }

    /// Returns the extensions in the order of their frames.
    fn parse(padding: &[u8], nb_frames: usize) -> Result<Vec<ExtensionData<&[u8]>>, Error> {
        let mut iter = ExtensionIterator::new(padding, nb_frames);
        let mut extensions = Vec::new();
        while let Some(ext) = iter.next()? {
            extensions.push(ext);
        }
        extensions.sort_by_key(|ext| ext.frame);
        Ok(extensions)
    }

    // Upstream C: tests/test_opus_extensions.c:test_extensions_generate_from_iterators
    #[test]
    fn ranges_select_and_move_frames() {
        let extensions = [(3, &b"a"[..]), (3, b""), (32, b"DRED"), (32, b"DRED2")];
        let ext = |source: usize, frame| {
            let (id, data) = extensions[source];
            ExtensionData { id, frame, data }
        };
        let mut packet = [0; 64];
        let list: [_; 4] = array::from_fn(|frame| ext(frame, frame));
        let len = write_extensions(&mut packet, &list, [], 4).expect("generate");
        let packet = &packet[..len];

        let overlapping = [select(packet, 4, 0..3, 0), select(packet, 4, 2..4, 2)];
        assert_eq!(write_ranges(overlapping, 4), Err(Error::BadArg));
        let overlapping = [select(packet, 4, 0..3, 0), select(packet, 4, 3..4, 2)];
        assert_eq!(write_ranges(overlapping, 4), Err(Error::BadArg));
        let all = [select(packet, 4, 0..3, 0), select(packet, 4, 3..4, 3)];
        assert_eq!(write_ranges(all, 4).as_deref(), Ok(packet));

        for output0 in 0..4 {
            for output1 in output0 + 1..4 {
                for source0 in 0..4 {
                    for source1 in 0..4 {
                        let ranges = [
                            select(packet, 4, source0..source0 + 1, output0),
                            select(packet, 4, source1..source1 + 1, output1),
                        ];
                        let out = write_ranges(ranges, 4).expect("generate");
                        let expected = vec![ext(source0, output0), ext(source1, output1)];
                        assert_eq!(parse(&out, 4), Ok(expected));
                    }
                }
            }
        }
    }

    // Upstream C: tests/test_opus_extensions.c:test_random_extensions_parse
    #[test]
    fn random_ranges_keep_their_extensions() {
        let mut rng = TestRng::from_iseed(0xC001_C0DE);
        let mut valid = 0;
        for _ in 0..20_000 {
            let mut below = |end: usize| rng.next_u32() as usize % end;
            let payload: Vec<u8> = (0..below(201)).map(|_| below(256) as u8).collect();
            let nb_frames = below(MAX_FRAMES) + 1;
            let Ok(extensions) = parse(&payload, nb_frames) else {
                continue;
            };
            valid += 1;

            let mut out = [0; 201];
            let len = write_extensions(&mut out, &extensions, [], nb_frames).expect("generate");
            let all = write_ranges([select(&payload, nb_frames, 0..nb_frames, 0)], nb_frames);
            assert_eq!(all.as_deref(), Ok(&out[..len]));

            let begin = below(nb_frames);
            let end = begin + 1 + below(nb_frames - begin);
            let output = below(MAX_FRAMES - (end - begin) + 1);
            let used = output + end - begin;
            let nb_output = used + below(MAX_FRAMES - used + 1);
            let some = write_ranges([select(&payload, nb_frames, begin..end, output)], nb_output)
                .expect("generate");
            let expected: Vec<_> = extensions
                .iter()
                .filter(|ext| (begin..end).contains(&ext.frame))
                .map(|ext| ExtensionData {
                    frame: ext.frame - begin + output,
                    ..*ext
                })
                .collect();
            assert_eq!(parse(&some, nb_output), Ok(expected));
        }
        assert!(valid > 1000, "only {valid} valid payloads");
    }

    // Upstream C: tests/test_opus_extensions.c:test_extension_iterator_frame_max
    #[test]
    fn iterator_stops_at_the_end_of_its_frames() {
        let ids = |padding: &[u8], nb_frames, frame_max| {
            let mut iter = ExtensionIterator::new(padding, nb_frames);
            iter.set_frame_max(frame_max);
            let mut ids = Vec::new();
            while let Some(ext) = iter.next().expect("valid extensions") {
                ids.push(ext.id);
            }
            ids
        };
        assert_eq!(ids(&[0x06, 0x04, 124 << 1], 3, 1), [3]);
        assert_eq!(ids(&[0x02, 0x06, 0x04, 124 << 1], 2, 5), [3]);
    }

    #[test]
    fn iterator_returns_an_empty_short_extension_once_per_frame() {
        let frames = |padding: &[u8]| -> Vec<_> {
            let extensions = parse(padding, 3).expect("valid extensions");
            extensions.iter().map(|ext| (ext.frame, ext.id)).collect()
        };
        let once = [(0, 3), (1, 3), (2, 3)];
        assert_eq!(frames(&[0x06, 0x06, 0x05, 0x06, 0x05]), once);
        assert_eq!(frames(&[0x06, 0x05, 0x02, 0x06, 0x05]), once);
        assert_eq!(frames(&[0x02, 0x06, 0x02, 0x06, 0x06]), once[1..]);
        assert_eq!(frames(&[0x07, b'a', 0x07, b'b']), [(0, 3), (0, 3)]);
    }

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
