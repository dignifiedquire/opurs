//! Decodes a file to WAV or raw samples.

#[cfg(unix)]
use std::os::fd::AsFd;
#[cfg(windows)]
use std::os::windows::io::AsHandle;
use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom},
    ops::RangeInclusive,
    path::{Path, PathBuf},
};

use opurs::{
    Input, SampleRate,
    multistream::{Decoder, Layout},
    packet::count_samples,
};
use same_file::Handle;

use crate::{
    downmix::mix_to_stereo,
    error::Error,
    headers::Head,
    output::{DECODER_RATE, Finish, Output, Settings, is_regular_file},
    position::Position,
    print_message,
    reader::{AudioPage, Event, Reader},
    wav::Format,
};

/// The samples of a packet for each channel, 120 ms.
const MAX_PACKET_SAMPLES: usize = 5760;

/// The sample rates of the output.
const RATES: RangeInclusive<i64> = 8000..=192_000;

#[derive(Debug, clap::Args)]
pub(crate) struct Options {
    /// File to decode, `-` for the standard input
    pub(crate) input: PathBuf,
    /// File to write, `-` for the standard output
    output: PathBuf,
    /// Sample rate of the output in Hz, by default the original rate
    #[arg(long, value_name = "HZ", value_parser = clap::value_parser!(u32).range(RATES))]
    rate: Option<u32>,
    /// Mix all channels to stereo
    #[arg(long)]
    force_stereo: bool,
    /// Change the volume, negative values are quieter
    #[arg(
        long,
        value_name = "DB",
        default_value_t = 0.0,
        allow_negative_numbers = true
    )]
    gain: f32,
    /// Do not add dither to 16-bit samples
    #[arg(long)]
    no_dither: bool,
    /// Write samples as 32-bit floating point
    #[arg(long)]
    float: bool,
    /// Write WAV also to other files and to the standard output
    #[arg(long)]
    force_wav: bool,
}

/// Decodes a file and returns the number of problems.
// Upstream C: opus-tools/src/opusdec.c:main
pub(crate) fn decode(options: &Options) -> Result<u64, Error> {
    let mut input = open_input(&options.input, &options.output)?;
    let mut job = Job::new(options);
    // The output depends on all links, but a pipe can only show the first one.
    if is_regular_file(&input) {
        let start = input.stream_position()?;
        if let Some(links) = Links::read(&input) {
            job.choose_settings(&links);
        }
        input.seek(SeekFrom::Start(start))?;
    }
    let result = job.decode_links(&input);
    job.report_losses();
    // The samples before an error are still of use.
    let finish = job.output.take().map(Output::finish).transpose();
    result?;
    match finish.map_err(Error::Write)?.ok_or(Error::NoAudio)? {
        Finish::Complete => {}
        Finish::NoLengths => job.warn("the WAV header has no lengths"),
    }
    Ok(job.problems)
}

/// Returns whether this is the standard input or output.
pub(crate) fn is_standard(path: &Path) -> bool {
    path == Path::new("-")
}

/// Returns a file for the standard input or output, because only files can seek.
#[cfg(unix)]
pub(crate) fn clone_handle(stream: &impl AsFd) -> io::Result<File> {
    let handle = stream.as_fd().try_clone_to_owned()?;
    Ok(handle.into())
}

/// Returns a file for the standard input or output, because only files can seek.
#[cfg(windows)]
pub(crate) fn clone_handle(stream: &impl AsHandle) -> io::Result<File> {
    let handle = stream.as_handle().try_clone_to_owned()?;
    Ok(handle.into())
}

/// Opens the input.
///
/// # Errors
///
/// If the input cannot be read, or if `output` would overwrite it.
pub(crate) fn open_input(input: &Path, output: &Path) -> Result<File, Error> {
    let input = if is_standard(input) {
        clone_handle(&io::stdin())?
    } else {
        File::open(input)?
    };
    // `opusdec` and `opusenc` do not check it, and destroy the file.
    if is_output(&input, output)? {
        return Err(Error::SameFile);
    }
    Ok(input)
}

fn is_output(input: &File, output: &Path) -> io::Result<bool> {
    // Two pipes or terminals can be the same without a loss.
    if !is_regular_file(input) {
        return Ok(false);
    }
    let output = if is_standard(output) {
        clone_handle(&io::stdout())
    } else if fs::metadata(output).is_ok_and(|metadata| metadata.is_file()) {
        // On macOS, `/dev/stdout` has only the access that the redirect gave.
        File::open(output).or_else(|_| File::options().append(true).open(output))
    } else {
        return Ok(false);
    };
    // An output without any access cannot be written either.
    let Ok(output) = output.and_then(Handle::from_file) else {
        return Ok(false);
    };
    Ok(Handle::from_file(input.try_clone()?)? == output)
}

/// The headers that decide about the output.
#[derive(Debug)]
struct Links {
    first: Head,
    has_other_rate: bool,
    has_other_channels: bool,
}

impl Links {
    fn new(first: Head) -> Self {
        Self {
            first,
            has_other_rate: false,
            has_other_channels: false,
        }
    }

    /// Reads all links up to the first error. The error shows up again when the audio is decoded.
    // Upstream C: opusfile/src/opusfile.c:op_open_seekable2
    fn read(input: impl Read) -> Option<Self> {
        let mut reader = Reader::new(input);
        let mut links = None::<Self>;
        while let Ok(Some(event)) = reader.next_event() {
            let Event::Start(start) = event else { continue };
            if reader.main_serial() != Some(start.serial) {
                continue;
            }
            let head = start.head;
            if let Some(links) = &mut links {
                links.has_other_rate |= original_rate(&head) != original_rate(&links.first);
                links.has_other_channels |= head.channels != links.first.channels;
            } else {
                links = Some(Self::new(head));
            }
        }
        links
    }
}

/// Returns the rate in the header, or that of the decoder if it is unknown.
fn original_rate(head: &Head) -> u32 {
    match head.input_rate {
        0 => DECODER_RATE,
        rate => rate,
    }
}

/// The first Opus stream of a link.
#[derive(Debug)]
struct Link {
    /// The number in [`Event::Audio`].
    number: usize,
    decoder: Decoder,
    channels: usize,
    position: Position,
    pcm: Vec<f32>,
}

#[derive(Debug)]
struct Job<'a> {
    options: &'a Options,
    settings: Option<Settings>,
    /// Another number of channels is allowed.
    is_mixed: bool,
    /// The rate that all links should have, or `None` if it does not matter.
    expected_rate: Option<u32>,
    output: Option<Output>,
    problems: u64,
    gaps: u64,
    invalid_packets: u64,
    skipped_bytes: u64,
    lost_pages: u64,
}

impl<'a> Job<'a> {
    fn new(options: &'a Options) -> Self {
        Self {
            options,
            settings: None,
            is_mixed: options.force_stereo,
            expected_rate: None,
            output: None,
            problems: 0,
            gaps: 0,
            invalid_packets: 0,
            skipped_bytes: 0,
            lost_pages: 0,
        }
    }

    fn warn(&self, message: &str) {
        print_message(&self.options.input, &format!("warning: {message}"));
    }

    // Upstream C: opus-tools/src/opusdec.c:main
    fn choose_settings(&mut self, links: &Links) -> Settings {
        let options = self.options;
        let head = &links.first;
        let original_rate = original_rate(head);
        let mut rate = original_rate;
        if let Some(forced_rate) = options.rate {
            rate = forced_rate;
        } else if links.has_other_rate {
            self.warn("the original sample rate changes, so the output has 48000 Hz");
            rate = DECODER_RATE;
        } else if !RATES.contains(&rate.into()) {
            self.warn(&format!(
                "the original sample rate is {rate} Hz, so the output has 48000 Hz"
            ));
            rate = DECODER_RATE;
        } else {
            self.expected_rate = Some(rate);
        }
        if links.has_other_channels && !self.is_mixed {
            self.warn("the number of channels changes, so the output is stereo");
            self.is_mixed = true;
        }
        let extension = options.output.extension();
        let is_wav = extension.is_some_and(|extension| extension.eq_ignore_ascii_case("wav"));
        let settings = Settings {
            rate,
            family: head.family,
            channels: if self.is_mixed { 2 } else { head.channels },
            format: if options.float {
                Format::Float32
            } else {
                Format::Signed16
            },
            has_dither: !options.no_dither,
            has_header: is_wav || options.force_wav,
        };
        self.settings = Some(settings);
        settings
    }

    fn decode_links(&mut self, input: impl Read) -> Result<(), Error> {
        let mut reader = Reader::new(input);
        let mut link = None;
        let mut streams = 0;
        loop {
            let event = reader.next_event();
            self.skipped_bytes = reader.skipped_bytes();
            // Refused streams are no loss, because only the first one of a link is played.
            self.lost_pages = reader.problems().lost_pages;
            match event? {
                None => break,
                Some(Event::Link) => {
                    self.end_link(link.take())?;
                    streams = 0;
                }
                Some(Event::Start(start)) => {
                    if reader.main_serial() == Some(start.serial) {
                        link = Some(self.start_link(streams, &start.head)?);
                    }
                    streams += 1;
                }
                Some(Event::Audio(number, page)) => {
                    if let Some(link) = link.as_mut().filter(|link| link.number == number) {
                        self.decode_page(link, &page)?;
                    }
                }
            }
        }
        self.end_link(link)
    }

    // Upstream C: opusfile/src/opusfile.c:op_make_decode_ready, opusfile/src/opusfile.c:op_update_gain
    fn start_link(&mut self, number: usize, head: &Head) -> Result<Link, Error> {
        if head.family > 1 {
            return Err(Error::NoSpeakers(head.family));
        }
        let settings = match self.settings {
            Some(settings) => settings,
            None => self.choose_settings(&Links::new(head.clone())),
        };
        if !self.is_mixed && head.channels != settings.channels {
            return Err(Error::Channels(settings.channels, head.channels));
        }
        if self
            .expected_rate
            .is_some_and(|rate| rate != original_rate(head))
        {
            self.warn(&format!(
                "the original sample rate changes to {} Hz, but the output keeps {} Hz",
                original_rate(head),
                settings.rate
            ));
        }
        let mapping: &[u8] = if head.family == 0 {
            &[0, 1]
        } else {
            &head.mapping
        };
        let channels = usize::from(head.channels);
        let mapping = mapping.get(..channels).unwrap_or(mapping);
        let layout = Layout::new(head.streams, head.coupled_streams, mapping)?;
        let mut decoder = Decoder::new(SampleRate::Hz48000, &layout)?;
        let gain = (self.options.gain * 256.0).round_ties_even() as i32;
        let gain = gain.clamp(-98_302, 98_303) + i32::from(head.gain);
        decoder.set_gain(gain.clamp(i16::MIN.into(), i16::MAX.into()) as i16);
        Ok(Link {
            number,
            decoder,
            channels,
            position: Position::new(head.pre_skip),
            pcm: vec![0.0; MAX_PACKET_SAMPLES * channels],
        })
    }

    fn decode_page(&mut self, link: &mut Link, page: &AudioPage) -> Result<(), Error> {
        let lens = page.packets.iter().map(|packet| {
            // Upstream C: opusfile/src/opusfile.c:op_get_packet_duration
            count_samples(packet, SampleRate::Hz48000).unwrap_or(0)
        });
        let lens = lens.collect::<Vec<_>>();
        let samples = lens.iter().sum::<usize>();
        let is_playable = link.position.start_page(page, samples as u64)?;
        self.invalid_packets += lens.iter().filter(|&&len| len == 0).count() as u64;
        if samples > 0 {
            self.open_output()?;
        }
        if !is_playable {
            return Ok(());
        }
        for (packet, &samples) in page.packets.iter().zip(&lens).filter(|&(_, &len)| len > 0) {
            let range = link.position.next_packet(samples as u64);
            let pcm = link
                .pcm
                .get_mut(..samples * link.channels)
                .unwrap_or_default();
            if link
                .decoder
                .decode_float(Input::Packet(packet), pcm)
                .is_err()
            {
                link.position.skip_after_loss();
                self.invalid_packets += 1;
                continue;
            }
            let range = range.start as usize * link.channels..range.end as usize * link.channels;
            let pcm = pcm.get(range).unwrap_or_default();
            let Some(output) = &mut self.output else {
                continue;
            };
            if pcm.is_empty() {
                continue;
            }
            let result = if self.is_mixed {
                output.write(&mix_to_stereo(pcm, link.channels))
            } else {
                output.write(pcm)
            };
            result.map_err(Error::Write)?;
        }
        Ok(())
    }

    /// Creates the output as soon as it is certain that the input has audio.
    fn open_output(&mut self) -> Result<(), Error> {
        let Some(settings) = self.settings.filter(|_| self.output.is_none()) else {
            return Ok(());
        };
        let file = if is_standard(&self.options.output) {
            clone_handle(&io::stdout())
        } else {
            File::create(&self.options.output)
        };
        let output = file.and_then(|file| Output::new(file, settings));
        self.output = Some(output.map_err(Error::Write)?);
        Ok(())
    }

    fn end_link(&mut self, link: Option<Link>) -> Result<(), Error> {
        let Some(link) = link else { return Ok(()) };
        self.gaps += link.position.gaps();
        if link.position.ends_too_early() {
            self.problems += 1;
            self.warn("the position at the end is too small");
        }
        let Some(output) = &mut self.output else {
            return Ok(());
        };
        output.end_link().map_err(Error::Write)
    }

    /// Shows how much of the input is lost.
    fn report_losses(&mut self) {
        for (count, problem) in [
            (self.gaps, "gaps in the audio"),
            (self.invalid_packets, "invalid packets"),
            (self.lost_pages, "pages of a stream without a start"),
            (self.skipped_bytes, "bytes outside of intact pages"),
        ] {
            if count > 0 {
                self.warn(&format!("{problem} ({count})"));
                self.problems += 1;
            }
        }
    }
}
