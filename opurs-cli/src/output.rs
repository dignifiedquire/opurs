//! Converts decoded samples and writes them to a file or a pipe.

use std::{
    fs::File,
    io::{self, BufWriter, Seek, SeekFrom, Write},
};

use opurs::packet::SoftClip;
#[cfg(windows)]
use winapi_util::file;

use crate::{
    dither::Dither,
    resample::Resampler,
    wav::{self, Format},
};

/// The sample rate of the decoder.
pub(crate) const DECODER_RATE: u32 = 48_000;

/// The properties of the output that stay the same in all links.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    pub(crate) rate: u32,
    pub(crate) family: u8,
    pub(crate) channels: u8,
    pub(crate) format: Format,
    pub(crate) has_dither: bool,
    pub(crate) has_header: bool,
}

/// Whether the output has everything that it needs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Finish {
    Complete,
    /// The WAV header has no lengths, because the output is a pipe or too long.
    NoLengths,
}

#[derive(Debug)]
pub(crate) struct Output {
    file: BufWriter<File>,
    settings: Settings,
    /// The length of the WAV header, or 0 for raw samples.
    header_len: u32,
    data_len: u64,
    channel_order: Option<&'static [usize]>,
    clip: SoftClip,
    dither: Option<Dither>,
    resampler: Option<Resampler>,
    /// The frames of this link so far, at the rate of the decoder and in the output.
    link_in: u64,
    link_out: u64,
}

impl Output {
    // Upstream C: opus-tools/src/opusdec.c:out_file_open
    pub(crate) fn new(file: File, settings: Settings) -> io::Result<Self> {
        let Settings {
            rate,
            family,
            channels,
            format,
            ..
        } = settings;
        let mut file = BufWriter::new(file);
        let mut header_len = 0;
        if settings.has_header {
            let header = wav::header(rate, family, channels, format);
            file.write_all(&header)?;
            header_len = header.len() as u32;
        }
        let has_dither = settings.has_dither && format == Format::Signed16;
        let order = wav::channel_order(family, channels).filter(|_| settings.has_header);
        let channels = usize::from(channels);
        Ok(Self {
            file,
            settings,
            header_len,
            data_len: 0,
            channel_order: order,
            clip: SoftClip::new(channels),
            dither: has_dither.then(|| Dither::new(rate, channels)),
            resampler: (rate != DECODER_RATE)
                .then(|| Resampler::new(settings.channels, DECODER_RATE, rate)),
            link_in: 0,
            link_out: 0,
        })
    }

    /// Writes the samples of a single packet, in the channel order of Opus.
    pub(crate) fn write(&mut self, pcm: &[f32]) -> io::Result<()> {
        self.link_in += (pcm.len() / usize::from(self.settings.channels)) as u64;
        let Some(order) = self.channel_order else {
            return self.write_link(pcm);
        };
        let frames = pcm.chunks_exact(order.len());
        let pcm = frames.flat_map(|frame| order.iter().filter_map(|&i| frame.get(i)));
        self.write_link(&pcm.copied().collect::<Vec<_>>())
    }

    /// Writes the last samples of a link. The resampler still has them.
    // Upstream C: opus-tools/src/opusdec.c:drain_resampler
    pub(crate) fn end_link(&mut self) -> io::Result<()> {
        if let Some(resampler) = &self.resampler {
            let channels = usize::from(self.settings.channels);
            for zeros in vec![0.0; resampler.latency() * channels].chunks(100 * channels) {
                self.write_link(zeros)?;
            }
        }
        if let Some(resampler) = &mut self.resampler {
            resampler.reset();
        }
        self.link_in = 0;
        self.link_out = 0;
        Ok(())
    }

    // Upstream C: opus-tools/src/opusdec.c:audio_write
    fn write_link(&mut self, pcm: &[f32]) -> io::Result<()> {
        let channels = usize::from(self.settings.channels);
        let link_len = self.link_in * u64::from(self.settings.rate) / u64::from(DECODER_RATE);
        let max_frames = usize::try_from(link_len - self.link_out).unwrap_or(usize::MAX);
        // The clipping and the dither depend on the chunks.
        let (mut pcm, chunk) = match &mut self.resampler {
            Some(resampler) => (resampler.resample(pcm), 1024 * channels),
            None => (pcm.to_vec(), pcm.len().max(1)),
        };
        pcm.truncate(max_frames.saturating_mul(channels));
        self.link_out += (pcm.len() / channels) as u64;
        for pcm in pcm.chunks_mut(chunk) {
            self.write_chunk(pcm)?;
        }
        Ok(())
    }

    fn write_chunk(&mut self, pcm: &mut [f32]) -> io::Result<()> {
        let bytes = match self.settings.format {
            Format::Float32 => pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect(),
            Format::Signed16 => {
                self.clip.apply(pcm);
                let samples = match &mut self.dither {
                    Some(dither) => dither.convert(pcm),
                    None => pcm.iter().map(|&sample| to_16_bits(sample)).collect(),
                };
                samples
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect::<Vec<_>>()
            }
        };
        self.data_len += bytes.len() as u64;
        self.file.write_all(&bytes)
    }

    /// Writes the lengths into the WAV header.
    // Upstream C: opus-tools/src/opusdec.c:main
    pub(crate) fn finish(mut self) -> io::Result<Finish> {
        self.end_link()?;
        self.file.flush()?;
        if self.header_len == 0 {
            return Ok(Finish::Complete);
        }
        let data_len = u32::try_from(self.data_len).ok();
        let Some(data_len) = data_len.filter(|&len| len < wav::UNKNOWN_LEN) else {
            return Ok(Finish::NoLengths);
        };
        if !is_regular_file(self.file.get_ref()) {
            return Ok(Finish::NoLengths);
        }
        self.file.seek(SeekFrom::Start(4))?;
        self.file
            .write_all(&(data_len + self.header_len - 8).to_le_bytes())?;
        self.file
            .seek(SeekFrom::Start((self.header_len - 4).into()))?;
        self.file.write_all(&data_len.to_le_bytes())?;
        self.file.flush()?;
        Ok(Finish::Complete)
    }
}

/// Returns whether seeking works.
#[cfg(unix)]
pub(crate) fn is_regular_file(file: &File) -> bool {
    file.metadata().is_ok_and(|metadata| metadata.is_file())
}

/// Returns whether seeking works. In a pipe it succeeds without any effect, and
/// [`File::metadata`] shows a pipe as a regular file.
#[cfg(windows)]
pub(crate) fn is_regular_file(file: &File) -> bool {
    file::typ(file).is_ok_and(|kind| kind.is_disk())
}

fn to_16_bits(sample: f32) -> i16 {
    (sample * 32_768.0)
        .clamp(-32_768.0, 32_767.0)
        .round_ties_even() as i16
}
