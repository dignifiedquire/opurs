//! Reads FLAC files. `claxon` decodes the frames, and everything else is here.

use std::{
    io::{self, ErrorKind, Read},
    mem,
    path::Path,
};

use claxon::{
    Error as FrameError,
    frame::{Block, FrameReader},
    input::ReadBytes,
};
use crc::{CRC_16_UMTS, Crc};

use crate::{
    error::Error,
    headers::{Comments, split_string, until_nul},
    input::{read_up_to, skip},
    ogg_flac::OggFlac,
    picture, print_message, terminal_text,
};

pub(crate) const FLAC_START: &[u8] = b"fLaC";

/// The most comments that libFLAC reads from a block.
const MAX_COMMENTS: u32 = 100_000;

/// The most bytes of a frame. The largest one without compression has half of them.
const MAX_FRAME_LEN: usize = 1 << 22;

/// The most bytes in the header of a frame.
const MAX_HEADER_LEN: usize = 16;

/// The bytes that the reader gets at once.
const PIECE_LEN: u64 = 1 << 15;

/// How often the search for an intact frame can go over the whole file.
const MAX_SEARCHES: u64 = 16;

// Upstream C: flac/src/libFLAC/crc.c:FLAC__crc16
static FRAME_CHECKSUM: Crc<u16> = Crc::<u16>::new(&CRC_16_UMTS);

/// The metadata that the output does not get.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Discard {
    Nothing,
    Pictures,
    Everything,
}

/// The format and the length of the audio.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamInfo {
    pub(crate) rate: u32,
    pub(crate) channels: u8,
    pub(crate) bits: u8,
    /// The samples for each channel, or 0 if the encoder did not know them.
    pub(crate) len: u64,
}

impl StreamInfo {
    // Upstream C: flac/src/libFLAC/stream_decoder.c:read_metadata_streaminfo_
    fn decode(block: &[u8]) -> Option<Self> {
        // The sizes of blocks and frames are in front, and the checksum of the audio follows.
        let packed = u64::from_be_bytes(*block.get(10..34)?.first_chunk()?);
        Some(Self {
            rate: (packed >> 44) as u32,
            channels: (packed >> 41 & 7) as u8 + 1,
            bits: (packed >> 36 & 31) as u8 + 1,
            len: packed & 0xf_ffff_ffff,
        })
    }
}

/// Converts the metadata for the output.
#[derive(Debug)]
pub(crate) struct Metadata<'a> {
    /// The input, for the warnings.
    file: &'a Path,
    discard: Discard,
    comments: &'a mut Comments,
    /// The gain for the header, in 1/256 dB.
    pub(crate) gain: i16,
    /// A bit for each of the two icons, because a file can have only one of each.
    icons: u32,
}

impl<'a> Metadata<'a> {
    pub(crate) fn new(file: &'a Path, discard: Discard, comments: &'a mut Comments) -> Self {
        Self {
            file,
            discard,
            comments,
            gain: 0,
            icons: 0,
        }
    }

    fn warn(&self, message: &str) {
        print_message(self.file, &format!("warning: {message}"));
    }

    /// Reads all blocks in front of the audio.
    // Upstream C: flac/src/libFLAC/stream_decoder.c:read_metadata_
    fn read(&mut self, reader: &mut impl Read) -> Result<StreamInfo, Error> {
        if read_up_to(reader, 4)? != FLAC_START {
            return Err(Error::FlacMetadata);
        }
        let mut info = None;
        loop {
            let header = read_up_to(reader, 4)?;
            let &[kind, a, b, c] = header.first_chunk().ok_or(Error::FlacMetadata)?;
            let len = u64::from(u32::from_be_bytes([0, a, b, c]));
            let is_last = kind & 0x80 != 0;
            let kind = kind & 0x7f;
            let is_read = match kind {
                0 => true,
                4 => self.discard != Discard::Everything,
                6 => self.discard == Discard::Nothing,
                _ => false,
            };
            let read_len = if is_read {
                let block = read_up_to(reader, len)?;
                match kind {
                    0 => info = StreamInfo::decode(&block),
                    4 => self.add_comments(&block)?,
                    _ => self.add_picture(&block)?,
                }
                block.len() as u64
            } else {
                skip(reader, len)?
            };
            if read_len < len {
                return Err(Error::FlacMetadata);
            }
            if is_last {
                return info.ok_or(Error::FlacMetadata);
            }
        }
    }

    // Upstream C: opus-tools/src/flac.c:metadata_callback, flac/src/libFLAC/stream_decoder.c:read_metadata_vorbiscomment_
    fn add_comments(&mut self, block: &[u8]) -> Result<(), Error> {
        let mut rest = block;
        split_string(&mut rest).ok_or(Error::FlacMetadata)?;
        let (count, mut rest) = rest.split_first_chunk().ok_or(Error::FlacMetadata)?;
        let count = u32::from_le_bytes(*count);
        if count > MAX_COMMENTS {
            return Err(Error::FlacMetadata);
        }
        let (mut reference_loudness, mut album_gain, mut track_gain) = (None, None, None);
        for _ in 0..count {
            if rest.is_empty() {
                break;
            }
            let comment = split_string(&mut rest).ok_or(Error::FlacMetadata)?;
            let comment = until_nul(comment);
            let mut parts = comment.splitn(2, |&byte| byte == b'=');
            let key = parts.next().unwrap_or_default();
            let Some(value) = parts.next() else {
                let text = terminal_text(comment);
                self.warn(&format!("the tag `{text}` has no value, so it is left out"));
                continue;
            };
            // Opus has another form for the gains, and none for the peaks.
            let gain = match key.to_ascii_uppercase().as_slice() {
                b"REPLAYGAIN_REFERENCE_LOUDNESS" => &mut reference_loudness,
                b"REPLAYGAIN_ALBUM_GAIN" => &mut album_gain,
                b"REPLAYGAIN_TRACK_GAIN" => &mut track_gain,
                b"REPLAYGAIN_ALBUM_PEAK" | b"REPLAYGAIN_TRACK_PEAK" => continue,
                _ => {
                    self.comments.add(comment)?;
                    continue;
                }
            };
            let number = parse_gain(value);
            if number.is_none() {
                // `opusenc` uses 0 for an invalid gain of the track.
                let text = terminal_text(comment);
                self.warn(&format!("the gain `{text}` is invalid, so it is left out"));
            }
            *gain = number.or(*gain);
        }
        if !rest.is_empty() {
            return Err(Error::FlacMetadata);
        }
        if let Some(gain) = album_gain {
            // The reference of R128 is 84 dB on this scale.
            self.gain = to_q8(gain + (84.0 - reference_loudness.unwrap_or(89.0)));
        }
        if let Some(gain) = track_gain {
            let gain = to_q8(gain - album_gain.unwrap_or(0.0));
            self.comments
                .add(format!("R128_TRACK_GAIN={gain}").as_bytes())?;
        }
        Ok(())
    }

    // Upstream C: opus-tools/src/flac.c:metadata_callback, flac/src/libFLAC/stream_decoder.c:read_metadata_picture_
    fn add_picture(&mut self, block: &[u8]) -> Result<(), Error> {
        let mut rest = block;
        let fields = picture::Fields::split(&mut rest).ok_or(Error::FlacMetadata)?;
        if !rest.is_empty() {
            return Err(Error::FlacMetadata);
        }
        let kind = fields.kind;
        let is_repeated_icon = matches!(kind, 1 | 2) && self.icons & kind != 0;
        let comment = picture::encode_comment(&fields).filter(|_| !is_repeated_icon);
        let Some(comment) = comment else {
            let message = "is not valid in Opus files, so it is left out";
            self.warn(&format!("a picture of type {kind} {message}"));
            return Ok(());
        };
        if matches!(kind, 1 | 2) {
            self.icons |= kind;
        }
        self.comments.add(&comment)
    }
}

/// The bytes of a FLAC file, which can be inside an Ogg file.
#[derive(Debug)]
pub(crate) enum Container<R> {
    Flac(R),
    Ogg(OggFlac<R>),
}

impl<R: Read> Read for Container<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Flac(reader) => reader.read(bytes),
            Self::Ogg(reader) => reader.read(bytes),
        }
    }
}

/// Reads the audio of a FLAC file.
#[derive(Debug)]
pub(crate) struct FlacReader<R> {
    frames: Frames<Container<R>>,
    pub(crate) info: StreamInfo,
    /// The samples for the next call. They are decoded in advance, so that most files that are not
    /// supported fail before there is an output.
    next: Vec<f32>,
    is_damaged: bool,
    /// The memory for the samples of a block.
    buffer: Vec<i32>,
}

impl<R: Read> FlacReader<R> {
    // Upstream C: opus-tools/src/flac.c:flac_open
    pub(crate) fn open(
        mut reader: Container<R>,
        metadata: &mut Metadata<'_>,
    ) -> Result<Self, Error> {
        let info = metadata.read(&mut reader)?;
        if ![8, 12, 16, 20, 24].contains(&info.bits) {
            return Err(Error::FlacBits(info.bits));
        }
        let mut reader = Self {
            frames: Frames::new(reader),
            info,
            next: Vec::new(),
            is_damaged: false,
            buffer: Vec::new(),
        };
        reader.next = reader.decode_block()?;
        Ok(reader)
    }

    /// Returns the interleaved samples of the next block. An empty result is the end.
    // Upstream C: opus-tools/src/flac.c:flac_read
    pub(crate) fn read(&mut self) -> Result<Vec<f32>, Error> {
        if self.next.is_empty() {
            return Ok(Vec::new());
        }
        let next = self.decode_block()?;
        Ok(mem::replace(&mut self.next, next))
    }

    /// Returns whether a part of the audio was damaged so far.
    pub(crate) fn is_damaged(&self) -> bool {
        let has_gap = matches!(&self.frames.reader, Container::Ogg(reader) if reader.has_gap());
        self.is_damaged || has_gap
    }

    /// Decodes the next intact frame, without the damaged ones in front of it.
    // Upstream C: flac/src/libFLAC/stream_decoder.c:FLAC__stream_decoder_process_single
    fn decode_block(&mut self) -> Result<Vec<f32>, Error> {
        let mut has_skipped = false;
        loop {
            self.frames.start = self.frames.at;
            let buffer = mem::take(&mut self.buffer);
            match FrameReader::new(&mut self.frames).read_next_or_eof(buffer) {
                Ok(Some(block)) if !fits(&block, self.frames.bits()) => {
                    self.is_damaged = true;
                    self.buffer = block.into_buffer();
                }
                Ok(Some(block)) => {
                    let has_other_channels = block.channels() != self.info.channels.into();
                    self.is_damaged |= has_skipped || has_other_channels;
                    // `opusenc` ends here too.
                    let samples = if has_other_channels {
                        Vec::new()
                    } else {
                        interleave(&block, self.frames.bits())
                    };
                    self.buffer = block.into_buffer();
                    return Ok(samples);
                }
                Ok(None) => return Ok(Vec::new()),
                Err(FrameError::IoError(error)) if !is_damage(&error) => return Err(error.into()),
                // Damaged data can look like this too.
                Err(FrameError::Unsupported(feature)) if self.frames.is_intact() => {
                    return Err(Error::FlacFeature(describe(feature)));
                }
                Err(_) => {}
            }
            has_skipped = true;
            // Other data can follow the last frame, but it rarely has the header of a frame.
            self.is_damaged |= self.frames.at - self.frames.start > MAX_HEADER_LEN;
            if !self.frames.find_next()? {
                return Ok(Vec::new());
            }
        }
    }
}

/// Reads bytes and keeps those of the current frame, because the search can go back to them.
#[derive(Debug)]
struct Frames<R> {
    reader: R,
    buffer: Vec<u8>,
    /// The start of the frame and the next byte in `buffer`.
    start: usize,
    at: usize,
    /// The bytes from `reader`, and the bytes that the search has read so far.
    len: u64,
    searched_len: u64,
}

impl<R: Read> Frames<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buffer: Vec::new(),
            start: 0,
            at: 0,
            len: 0,
            searched_len: 0,
        }
    }

    /// Returns the bits of a sample in the current frame, which `claxon` does not pass on.
    // Upstream C: flac/src/libFLAC/stream_decoder.c:read_frame_header_
    fn bits(&self) -> u32 {
        let code = self.buffer.get(self.start + 3).map(|byte| byte >> 1 & 7);
        match code {
            Some(1) => 8,
            Some(2) => 12,
            Some(4) => 16,
            Some(5) => 20,
            _ => 24,
        }
    }

    /// Goes to the next bytes that look like a frame. Returns `false` if there are none.
    // `opusenc` loses more frames, because libFLAC cannot go back behind its input buffer there.
    // Upstream C: flac/src/libFLAC/stream_decoder.c:frame_sync_
    fn find_next(&mut self) -> io::Result<bool> {
        self.searched_len += (self.at - self.start) as u64;
        // Without this limit, the time is quadratic if each header is damaged.
        self.start = if self.searched_len > MAX_SEARCHES * self.len {
            self.buffer.len()
        } else {
            self.start + 1
        };
        self.at = self.start;
        let mut last = 0;
        while let Some(byte) = self.read_u8_or_eof()? {
            if is_sync(last, byte) {
                self.at = self.start;
                return Ok(true);
            }
            self.start = self.at - 1;
            last = byte;
        }
        Ok(false)
    }

    /// Returns whether the checksum of the current frame is right.
    fn is_intact(&mut self) -> bool {
        self.at = self.start;
        // The checksum of a frame with its checksum at the end is 0.
        let mut digest = FRAME_CHECKSUM.digest();
        let mut last = None;
        while let Ok(Some(byte)) = self.read_u8_or_eof() {
            // The length is unknown, but the next frame starts behind the checksum.
            let is_next = self.at - self.start > 2 && last.is_some_and(|last| is_sync(last, byte));
            if is_next && digest.clone().finalize() == 0 {
                return true;
            }
            digest.update(last.as_slice());
            last = Some(byte);
        }
        digest.update(last.as_slice());
        digest.finalize() == 0
    }
}

impl<R: Read> ReadBytes for Frames<R> {
    fn read_u8(&mut self) -> io::Result<u8> {
        let byte = self.read_u8_or_eof()?;
        byte.ok_or_else(|| ErrorKind::UnexpectedEof.into())
    }

    fn read_u8_or_eof(&mut self) -> io::Result<Option<u8>> {
        if self.at == self.buffer.len() {
            self.buffer.drain(..self.start);
            self.at -= self.start;
            self.start = 0;
            if self.at >= MAX_FRAME_LEN {
                return Err(ErrorKind::InvalidData.into());
            }
            let mut piece = self.reader.by_ref().take(PIECE_LEN);
            self.len += piece.read_to_end(&mut self.buffer)? as u64;
        }
        let byte = self.buffer.get(self.at).copied();
        self.at += usize::from(byte.is_some());
        Ok(byte)
    }

    fn read_into(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        for byte in bytes {
            *byte = self.read_u8()?;
        }
        Ok(())
    }

    fn skip(&mut self, len: u32) -> io::Result<()> {
        for _ in 0..len {
            self.read_u8()?;
        }
        Ok(())
    }
}

/// Returns whether the bytes can be the start of a frame.
fn is_sync(first: u8, second: u8) -> bool {
    first == 0xff && second >> 1 == 0x7c
}

/// Returns whether [`Frames`] made this error, at the end of the file or of the longest frame.
fn is_damage(error: &io::Error) -> bool {
    let is_own_kind = matches!(
        error.kind(),
        ErrorKind::UnexpectedEof | ErrorKind::InvalidData
    );
    is_own_kind && error.get_ref().is_none() && error.raw_os_error().is_none()
}

/// Returns whether `bits` are enough for each sample. The checksum does not show this.
// Upstream C: flac/src/libFLAC/stream_decoder.c:read_frame_
fn fits(block: &Block, bits: u32) -> bool {
    let limit = 1 << (bits - 1);
    let mut channels = (0..block.channels()).map(|channel| block.channel(channel));
    channels.all(|samples| {
        samples
            .iter()
            .all(|sample| (-limit..limit).contains(sample))
    })
}

/// Returns the samples of all channels in turn.
// `opusenc` ends without an error at a block that is longer than STREAMINFO states, because its
// buffer has that length. Here, no audio is lost without a message.
// Upstream C: opus-tools/src/flac.c:write_callback
fn interleave(block: &Block, bits: u32) -> Vec<f32> {
    let scale = 1.0 / (1_u32 << (bits - 1)) as f32;
    let channels = (0..block.channels()).map(|channel| block.channel(channel));
    let channels = channels.collect::<Vec<_>>();
    let samples = (0..block.duration() as usize)
        .flat_map(|i| channels.iter().filter_map(move |channel| channel.get(i)));
    samples.map(|&sample| sample as f32 * scale).collect()
}

/// Returns what a file uses, for the message of `claxon`.
fn describe(feature: &'static str) -> &'static str {
    match feature {
        "unencoded binary is not yet implemented" => "escaped partitions",
        "header without bits per sample info" => "frames that do not state their bits",
        _ => feature,
    }
}

/// Returns the number at the start of a gain such as `-7.89 dB`.
fn parse_gain(text: &[u8]) -> Option<f64> {
    let text = text.trim_ascii_start();
    let is_number = |byte: &&u8| b"0123456789+-.eE".contains(byte);
    // No gain needs more digits.
    let len = text.iter().take(32).take_while(is_number).count();
    let text = str::from_utf8(text.get(..len)?).ok()?;
    (1..=len)
        .rev()
        .find_map(|len| text.get(..len)?.parse().ok())
}

/// Converts a gain from dB to 1/256 dB, within the limits of the type.
fn to_q8(gain: f64) -> i16 {
    (256.0 * gain + 0.5).floor() as i16
}
