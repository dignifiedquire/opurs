//! Reads samples from WAV files, FLAC files and raw audio.

use std::io::{self, Read};

use crate::{
    error::Error,
    flac::{Container, FlacReader, Metadata},
    wav::vorbis_order,
};

/// The format of the samples in the input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Format {
    Unsigned8,
    Signed16,
    Signed16BigEndian,
    Signed24,
    Signed24BigEndian,
    Signed32,
    Float32,
}

impl Format {
    /// Returns the length of a sample in bytes.
    fn sample_len(self) -> u8 {
        match self {
            Self::Unsigned8 => 1,
            Self::Signed16 | Self::Signed16BigEndian => 2,
            Self::Signed24 | Self::Signed24BigEndian => 3,
            Self::Signed32 | Self::Float32 => 4,
        }
    }

    // Upstream C: opus-tools/src/audio-in.c:wav_read, opus-tools/src/audio-in.c:wav_ieee_read
    fn decode(self, sample: &[u8]) -> f32 {
        match (self, sample) {
            (Self::Unsigned8, &[a]) => (f32::from(a) - 128.0) / 128.0,
            (Self::Signed16, &[a, b]) => f32::from(i16::from_le_bytes([a, b])) / 32_768.0,
            (Self::Signed16BigEndian, &[a, b]) => f32::from(i16::from_be_bytes([a, b])) / 32_768.0,
            // The 24 bits are the upper ones, and `f32` has space for all of them.
            (Self::Signed24, &[a, b, c]) | (Self::Signed24BigEndian, &[c, b, a]) => {
                i32::from_le_bytes([0, a, b, c]) as f32 / 2_147_483_648.0
            }
            (Self::Signed32, &[a, b, c, d]) => {
                i32::from_le_bytes([a, b, c, d]) as f32 / 2_147_483_648.0
            }
            (Self::Float32, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
            _ => 0.0,
        }
    }
}

/// Whether the length in a WAV header counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WavLength {
    Use,
    Ignore,
}

#[derive(Debug)]
enum Source<R> {
    Samples(R, Format),
    Flac(Box<FlacReader<R>>),
}

#[derive(Debug)]
pub(crate) struct Input<R> {
    source: Source<R>,
    pub(crate) rate: u32,
    pub(crate) channels: u16,
    /// The bits of a sample that carry audio. The encoder uses 24 at most.
    pub(crate) depth: u16,
    /// The speakers in the header of a WAV file, if it has them.
    pub(crate) speakers: Option<u32>,
    /// The gain for the header of the output, in 1/256 dB.
    pub(crate) gain: i16,
    /// The frames that are left, if the length is known.
    rest: Option<u64>,
    /// The channel of the input for each channel of the output.
    order: Option<&'static [usize]>,
}

impl<R: Read> Input<R> {
    // Upstream C: opus-tools/src/audio-in.c:raw_open
    pub(crate) fn raw(reader: R, format: Format, rate: u32, channels: u16) -> Self {
        Self {
            source: Source::Samples(reader, format),
            rate,
            channels,
            depth: 8 * u16::from(format.sample_len()),
            speakers: None,
            gain: 0,
            rest: None,
            order: None,
        }
    }

    // Upstream C: opus-tools/src/audio-in.c:wav_open
    pub(crate) fn wav(mut reader: R, length: WavLength) -> Result<Self, Error> {
        let start = read_up_to(&mut reader, 12)?;
        if !start.starts_with(b"RIFF") || !start.ends_with(b"WAVE") {
            return Err(Error::NoWav);
        }
        let len = find_chunk(&mut reader, b"fmt ")?.ok_or(Error::WavFormat)?;
        let chunk = read_up_to(&mut reader, len.min(40).into())?;
        skip(
            &mut reader,
            u64::from(len.saturating_sub(40)) + u64::from(len % 2),
        )?;
        let (fixed, rest) = chunk.split_first_chunk::<16>().ok_or(Error::WavFormat)?;
        let mut code = u16::from_le_bytes([fixed[0], fixed[1]]);
        let channels = u16::from_le_bytes([fixed[2], fixed[3]]);
        let bits = u16::from_le_bytes([fixed[14], fixed[15]]);
        let (mut depth, mut speakers) = (bits, None);
        if code == 0xfffe {
            let extension = rest.first_chunk::<24>().ok_or(Error::WavFormat)?;
            let valid = u16::from_le_bytes([extension[2], extension[3]]);
            if (1..=bits).contains(&valid) {
                depth = valid;
            }
            let bytes = [extension[4], extension[5], extension[6], extension[7]];
            speakers = Some(u32::from_le_bytes(bytes));
            code = u16::from_le_bytes([extension[8], extension[9]]);
        }
        let format = match (code, bits) {
            (1, 8) => Format::Unsigned8,
            (1, 16) => Format::Signed16,
            (1, 24) => Format::Signed24,
            // `opusenc` refuses this format, but other programs write it.
            (1, 32) => Format::Signed32,
            (3, 32) => Format::Float32,
            _ => return Err(Error::SampleFormat(code, bits)),
        };
        // `opusenc` ignores the valid bits of float samples too.
        if format == Format::Float32 {
            depth = 24;
        }
        let len = find_chunk(&mut reader, b"data")?.ok_or(Error::WavData)?;
        let frame_len = u32::from(channels) * u32::from(format.sample_len());
        // Programs that write to a pipe do not know the length, and use 0 or a very large one.
        let is_known = len > 4 * frame_len && len < (1 << 31) - 65_536;
        let has_length = is_known && length == WavLength::Use;
        Ok(Self {
            source: Source::Samples(reader, format),
            rate: u32::from_le_bytes([fixed[4], fixed[5], fixed[6], fixed[7]]),
            channels,
            depth,
            speakers,
            gain: 0,
            rest: has_length.then(|| u64::from(len.checked_div(frame_len).unwrap_or(0))),
            order: vorbis_order(channels),
        })
    }

    // Upstream C: opus-tools/src/flac.c:flac_open
    pub(crate) fn flac(reader: Container<R>, mut metadata: Metadata<'_>) -> Result<Self, Error> {
        let reader = FlacReader::open(reader, &mut metadata)?;
        let info = reader.info;
        Ok(Self {
            source: Source::Flac(Box::new(reader)),
            rate: info.rate,
            channels: info.channels.into(),
            depth: info.bits.into(),
            speakers: None,
            gain: metadata.gain,
            // An unknown length is 0, and only the frames limit the audio.
            rest: Some(info.len),
            // `opusenc` ignores the channel mask that a tag can have.
            order: vorbis_order(info.channels.into()),
        })
    }

    /// Reads interleaved samples in the channel order of Opus. An empty result is the end.
    ///
    /// The result has at most `frames` samples for each channel, but always a whole block of FLAC.
    // Upstream C: opus-tools/src/audio-in.c:wav_read
    pub(crate) fn read(&mut self, frames: usize) -> Result<Vec<f32>, Error> {
        let channels = usize::from(self.channels);
        let samples = match &mut self.source {
            Source::Samples(reader, format) => {
                let frames = self
                    .rest
                    .map_or(frames as u64, |rest| rest.min(frames as u64));
                let sample_len = usize::from(format.sample_len());
                let bytes = read_up_to(reader, frames * (channels * sample_len) as u64)?;
                let read_frames = bytes.chunks_exact(channels * sample_len);
                let samples = read_frames.flat_map(|frame| frame.chunks_exact(sample_len));
                samples.map(|sample| format.decode(sample)).collect()
            }
            Source::Flac(reader) => reader.read()?,
        };
        if let Some(rest) = &mut self.rest {
            *rest = rest.saturating_sub((samples.len() / channels) as u64);
        }
        let Some(order) = self.order else {
            return Ok(samples);
        };
        let frames = samples.chunks_exact(channels);
        let ordered = frames.flat_map(|frame| order.iter().filter_map(|&i| frame.get(i)));
        Ok(ordered.copied().collect())
    }

    /// Returns the frames that the header promises after the end of the input.
    pub(crate) fn missing_frames(&self) -> u64 {
        self.rest.unwrap_or(0)
    }

    /// Returns whether a part of the audio was damaged so far.
    pub(crate) fn is_damaged(&self) -> bool {
        matches!(&self.source, Source::Flac(reader) if reader.is_damaged())
    }
}

/// Returns the length of the next chunk with this identifier, or `None` at the end of the file.
// Upstream C: opus-tools/src/audio-in.c:find_wav_chunk
fn find_chunk(reader: &mut impl Read, id: &[u8; 4]) -> io::Result<Option<u32>> {
    loop {
        let header = read_up_to(reader, 8)?;
        let Some(&[a, b, c, d, len @ ..]) = header.first_chunk::<8>() else {
            return Ok(None);
        };
        let len = u32::from_le_bytes(len);
        if [a, b, c, d] == *id {
            return Ok(Some(len));
        }
        skip(reader, u64::from(len) + u64::from(len % 2))?;
    }
}

/// Reads `len` bytes, or less at the end of the file.
pub(crate) fn read_up_to(reader: &mut impl Read, len: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(len).read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Skips `len` bytes, or less at the end of the file. Returns their number.
// Upstream C: opus-tools/src/audio-in.c:seek_forward
pub(crate) fn skip(reader: &mut impl Read, len: u64) -> io::Result<u64> {
    io::copy(&mut reader.take(len), &mut io::sink())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_formats_have_the_same_scale() {
        for (format, bytes, expected) in [
            (
                Format::Unsigned8,
                &[0, 64, 128, 255][..],
                [-1.0, -0.5, 0.0, 127.0 / 128.0],
            ),
            (
                Format::Signed16,
                &[0, 0x80, 0, 0xc0, 1, 0, 0xff, 0x7f],
                [-1.0, -0.5, 2f32.powi(-15), 1.0 - 2f32.powi(-15)],
            ),
            (
                Format::Signed16BigEndian,
                &[0x80, 0, 0xc0, 0, 0, 1, 0x7f, 0xff],
                [-1.0, -0.5, 2f32.powi(-15), 1.0 - 2f32.powi(-15)],
            ),
            (
                Format::Signed24,
                &[0, 0, 0x80, 0, 0, 0xc0, 1, 0, 0, 0xff, 0xff, 0x7f],
                [-1.0, -0.5, 2f32.powi(-23), 1.0 - 2f32.powi(-23)],
            ),
            (
                Format::Signed24BigEndian,
                &[0x80, 0, 0, 0xc0, 0, 0, 0, 0, 1, 0x7f, 0xff, 0xff],
                [-1.0, -0.5, 2f32.powi(-23), 1.0 - 2f32.powi(-23)],
            ),
            (
                Format::Signed32,
                &[
                    0, 0, 0, 0x80, 0, 0, 0, 0xc0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f,
                ],
                [-1.0, -0.5, 2f32.powi(-31), 1.0],
            ),
        ] {
            let mut input = Input::raw(bytes, format, 48_000, 2);
            assert_eq!(input.read(960).unwrap(), expected, "{format:?}");
        }
    }

    #[test]
    fn an_incomplete_frame_at_the_end_is_left_out() {
        let mut input = Input::raw(&[0u8; 11][..], Format::Signed16, 48_000, 2);
        assert_eq!(input.read(960).unwrap().len(), 4);
        assert!(input.read(960).unwrap().is_empty());
    }
}
