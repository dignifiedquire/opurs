//! Encodes WAV files, FLAC files or raw samples.

use std::{
    collections::hash_map::RandomState,
    fs::File,
    hash::{BuildHasher, Hasher},
    io::{self, BufReader, BufWriter, Cursor, Read, Write},
    path::PathBuf,
};

use clap::ValueEnum;
use opurs::{
    Application, Bitrate, Channels, Complexity, FrameDuration, LsbDepth, PacketLoss,
    PhaseInversion, RateControl, SampleRate, Signal,
    multistream::{Encoder, MappingFamily},
};

use crate::{
    decode::{clone_handle, is_standard, open_input},
    downmix::InputMix,
    error::Error,
    extrapolate::extrapolate,
    flac::{Container, Discard, FLAC_START, Metadata},
    headers::{Comments, Head, encode_tags},
    input::{Format, Input, WavLength, read_up_to},
    ogg_flac::{OggFlac, START_LEN, is_ogg_flac},
    pages::PageWriter,
    print_message,
    resample::Resampler,
};

/// The sample rate of the encoder.
const ENCODER_RATE: u32 = 48_000;

/// The samples after a frame that the encoder gets for its decisions, 2 s.
const LOOKAHEAD: usize = 96_000;

/// The samples of the input that decide about the ones after its end.
const HISTORY: usize = 480;

/// The channel masks of WAV files with the speakers of Opus, and those without speakers.
// `opusenc` warns about 0x7, although Opus has these speakers for three channels.
const USUAL_SPEAKERS: [u32; 10] = [0, 0x1, 0x3, 0x4, 0x7, 0x33, 0x37, 0x3f, 0x63f, 0x70f];

#[derive(Debug, clap::Args)]
pub(crate) struct Options {
    /// WAV or FLAC file to encode, `-` for the standard input
    pub(crate) input: PathBuf,
    /// File to write, `-` for the standard output
    output: PathBuf,

    /// Bitrate in kbit/s for all channels, by default 64 for mono and 96 for stereo at 48 kHz
    #[arg(long, value_name = "KBPS", help_heading = "Encoding")]
    bitrate: Option<f64>,
    /// Let the bitrate follow the audio (default)
    #[arg(long, overrides_with_all = ["cvbr", "hard_cbr"], help_heading = "Encoding")]
    vbr: bool,
    /// Let the bitrate follow the audio only within limits
    #[arg(long, overrides_with_all = ["vbr", "hard_cbr"], help_heading = "Encoding")]
    cvbr: bool,
    /// Give all packets the same size
    #[arg(long, overrides_with_all = ["vbr", "cvbr"], help_heading = "Encoding")]
    hard_cbr: bool,
    /// Prefer music at low bitrates, without the automatic choice
    #[arg(long, overrides_with = "speech", help_heading = "Encoding")]
    music: bool,
    /// Prefer speech at low bitrates, without the automatic choice
    #[arg(long, overrides_with = "music", help_heading = "Encoding")]
    speech: bool,
    /// Complexity from 0 to 10, by default 10, the slowest and best
    #[arg(
        long,
        value_name = "N",
        alias = "complexity",
        value_parser = clap::value_parser!(u8).range(0..=10),
        help_heading = "Encoding"
    )]
    comp: Option<u8>,
    /// Longest duration of a packet in ms, by default 20
    #[arg(long, value_name = "MS", help_heading = "Encoding")]
    framesize: Option<FrameSize>,
    /// Expected packet loss in percent, by default 0
    #[arg(
        long,
        value_name = "PERCENT",
        value_parser = clap::value_parser!(u8).range(0..=100),
        help_heading = "Encoding"
    )]
    expect_loss: Option<u8>,
    /// Mix all channels to mono
    #[arg(
        long,
        overrides_with_all = ["downmix_stereo", "no_downmix"],
        help_heading = "Encoding"
    )]
    downmix_mono: bool,
    /// Mix all channels to stereo
    #[arg(
        long,
        overrides_with_all = ["downmix_mono", "no_downmix"],
        help_heading = "Encoding"
    )]
    downmix_stereo: bool,
    /// Keep surround audio at bitrates below 16 kbit/s for each channel
    #[arg(
        long,
        overrides_with_all = ["downmix_mono", "downmix_stereo"],
        help_heading = "Encoding"
    )]
    no_downmix: bool,
    /// Do not use phase inversion for stereo
    #[arg(long, help_heading = "Encoding")]
    no_phase_inv: bool,
    /// Longest audio on a page of the file in ms, by default 1000, or 0 for no limit
    #[arg(long, value_name = "MS", value_parser = parse_delay, help_heading = "Encoding")]
    max_delay: Option<f64>,
    /// Serial number of the stream, by default a random one
    #[arg(long, value_name = "N", help_heading = "Encoding")]
    serial: Option<u32>,

    /// Title of the track
    #[arg(long, help_heading = "Tags")]
    title: Vec<String>,
    /// Artist or author
    #[arg(long, help_heading = "Tags")]
    artist: Vec<String>,
    /// Album or collection
    #[arg(long, help_heading = "Tags")]
    album: Vec<String>,
    /// Number of the track
    #[arg(long, value_name = "N", help_heading = "Tags")]
    tracknumber: Vec<String>,
    /// Genre
    #[arg(long, help_heading = "Tags")]
    genre: Vec<String>,
    /// Date of the track
    #[arg(long, value_name = "YYYY-MM-DD", help_heading = "Tags")]
    date: Vec<String>,
    /// Any other tag
    #[arg(long, value_name = "TAG=VALUE", value_parser = parse_comment, help_heading = "Tags")]
    comment: Vec<String>,
    /// Space for later changes of the tags in bytes, by default 512
    #[arg(long, value_name = "BYTES", help_heading = "Tags")]
    padding: Option<u32>,
    /// Leave out the tags and the pictures of the input
    #[arg(long, help_heading = "Tags")]
    discard_comments: bool,
    /// Leave out the pictures of the input
    #[arg(long, help_heading = "Tags")]
    discard_pictures: bool,

    /// Read samples without a header, as with all other --raw options
    #[arg(long, help_heading = "Input")]
    raw: bool,
    /// Bits of a raw sample, by default 16
    #[arg(long, value_name = "BITS", help_heading = "Input")]
    raw_bits: Option<RawBits>,
    /// Sample rate of raw input in Hz, by default 48000
    #[arg(long, value_name = "HZ", help_heading = "Input")]
    raw_rate: Option<u32>,
    /// Channels of raw input, by default 2
    #[arg(long, value_name = "N", help_heading = "Input")]
    raw_chan: Option<u16>,
    /// Byte order of raw input, 1 for big endian, by default 0
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u8).range(0..=1),
        help_heading = "Input"
    )]
    raw_endianness: Option<u8>,
    /// Read WAV files up to their end, whatever length they state
    #[arg(long, help_heading = "Input")]
    ignorelength: bool,
}

impl Options {
    fn rate_control(&self) -> RateControl {
        if self.hard_cbr {
            RateControl::Cbr
        } else if self.cvbr {
            RateControl::ConstrainedVbr
        } else {
            RateControl::Vbr
        }
    }

    fn discard(&self) -> Discard {
        if self.discard_comments {
            Discard::Everything
        } else if self.discard_pictures {
            Discard::Pictures
        } else {
            Discard::Nothing
        }
    }

    /// Opens the input, and adds its tags to `comments`.
    // Upstream C: opus-tools/src/audio-in.c:open_audio_file
    fn open_input(&self, comments: &mut Comments) -> Result<Input<impl Read + use<>>, Error> {
        let mut reader = BufReader::new(open_input(&self.input, &self.output)?);
        let is_raw = self.raw
            || self.raw_bits.is_some()
            || self.raw_rate.is_some()
            || self.raw_chan.is_some()
            || self.raw_endianness.is_some();
        let start_len = if is_raw { 0 } else { START_LEN };
        let start = read_up_to(&mut reader, start_len)?;
        let is_flac = start.starts_with(FLAC_START);
        let is_ogg_flac = is_ogg_flac(&start);
        let reader = Cursor::new(start).chain(reader);
        let metadata = Metadata::new(&self.input, self.discard(), comments);
        if is_flac {
            return Input::flac(Container::Flac(reader), metadata);
        }
        if is_ogg_flac {
            return Input::flac(Container::Ogg(OggFlac::new(reader)), metadata);
        }
        if !is_raw {
            let length = if self.ignorelength {
                WavLength::Ignore
            } else {
                WavLength::Use
            };
            return Input::wav(reader, length);
        }
        let format = match (self.raw_bits, self.raw_endianness) {
            (Some(RawBits::Eight), _) => Format::Unsigned8,
            (None | Some(RawBits::Sixteen), Some(1)) => Format::Signed16BigEndian,
            (None | Some(RawBits::Sixteen), _) => Format::Signed16,
            // `opusenc` does not encode this format.
            (Some(RawBits::TwentyFour), Some(1)) => Format::Signed24BigEndian,
            (Some(RawBits::TwentyFour), _) => Format::Signed24,
        };
        let rate = self.raw_rate.unwrap_or(ENCODER_RATE);
        Ok(Input::raw(reader, format, rate, self.raw_chan.unwrap_or(2)))
    }

    /// Returns the tags, with those of the same option together.
    // `opusenc` has the order of the command line, which the fields of this structure do not keep.
    // Upstream C: opus-tools/src/opusenc.c:main
    fn comments(&self) -> Vec<String> {
        let mut comments = vec![concat!("ENCODER=opurs-cli ", env!("CARGO_PKG_VERSION")).into()];
        for (tag, values) in [
            ("title", &self.title),
            ("artist", &self.artist),
            ("album", &self.album),
            ("tracknumber", &self.tracknumber),
            ("genre", &self.genre),
            ("date", &self.date),
        ] {
            comments.extend(values.iter().map(|value| format!("{tag}={value}")));
        }
        comments.extend(self.comment.iter().cloned());
        let settings = self.settings();
        if !settings.is_empty() {
            comments.push(format!("ENCODER_OPTIONS={}", settings.join(" ")));
        }
        comments
    }

    /// Returns the options that change the audio or the pages, first those without a value.
    // `opusenc` has the order of the command line, which the fields of this structure do not keep.
    fn settings(&self) -> Vec<String> {
        let flags = [
            ("--vbr", self.vbr),
            ("--cvbr", self.cvbr),
            ("--hard-cbr", self.hard_cbr),
            ("--music", self.music),
            ("--speech", self.speech),
            ("--downmix-mono", self.downmix_mono),
            ("--downmix-stereo", self.downmix_stereo),
            ("--no-downmix", self.no_downmix),
            ("--no-phase-inv", self.no_phase_inv),
            ("--discard-comments", self.discard_comments),
            ("--discard-pictures", self.discard_pictures),
        ];
        let framesize = self.framesize.and_then(|size| size.to_possible_value());
        let values = [
            ("--bitrate", self.bitrate.map(|value| value.to_string())),
            ("--comp", self.comp.map(|value| value.to_string())),
            (
                "--framesize",
                framesize.map(|value| value.get_name().into()),
            ),
            (
                "--expect-loss",
                self.expect_loss.map(|value| value.to_string()),
            ),
            ("--max-delay", self.max_delay.map(|value| value.to_string())),
            ("--serial", self.serial.map(|value| value.to_string())),
            ("--padding", self.padding.map(|value| value.to_string())),
        ];
        let flags = flags.iter().filter(|(_, is_set)| *is_set);
        let flags = flags.map(|(option, _)| (*option).to_owned());
        let values = values.iter().filter_map(|(option, value)| {
            let value = value.as_ref()?;
            Some(format!("{option} {value}"))
        });
        flags.chain(values).collect()
    }

    fn warn(&self, message: &str) {
        print_message(&self.input, &format!("warning: {message}"));
    }

    /// Returns the bitrate in bits per second, if one is given.
    fn bits_per_second(&self) -> Option<i32> {
        self.bitrate.map(|bitrate| (bitrate * 1000.0) as i32)
    }

    /// Returns how to mix the input, or `None` if it stays as it is.
    // Upstream C: opus-tools/src/opusenc.c:main
    fn input_mix(&self, channels: u16) -> Result<Option<InputMix>, Error> {
        let bitrate = self.bits_per_second().unwrap_or(i32::MAX);
        let output = if self.downmix_mono {
            Channels::Mono
        } else if channels > 8 {
            // `opusenc` encodes these channels, but no player knows their speakers.
            return Err(Error::TooManyChannels(channels));
        } else if self.downmix_stereo {
            Channels::Stereo
        } else if !self.no_downmix
            && channels > 2
            && (1..16_000 * i32::from(channels)).contains(&bitrate)
        {
            self.warn("the bitrate is too low for surround, so the output is stereo");
            Channels::Stereo
        } else {
            return Ok(None);
        };
        let is_needed = channels > output as u16;
        Ok(is_needed.then(|| InputMix::new(channels, output)))
    }

    /// Creates an encoder with all settings.
    // Upstream C: opus-tools/src/opusenc.c:main
    fn encoder(&self, rate: u32, channels: u8, depth: u16) -> Result<Encoder, Error> {
        let family = if channels > 2 {
            MappingFamily::Vorbis
        } else {
            MappingFamily::Rtp
        };
        let rate = if rate < 44_100 { rate } else { ENCODER_RATE };
        let application = Application::Audio;
        let mut encoder = Encoder::surround(SampleRate::Hz48000, channels, family, application)?;
        let layout = encoder.layout();
        let streams = i32::from(layout.streams());
        let coupled_streams = i32::from(layout.coupled_streams());
        let channels = i32::from(channels);
        let bitrate = self.bits_per_second().unwrap_or_else(|| {
            let khz = ((rate + 1000) / 1000).clamp(8, 48) as i32;
            ((64_000 * streams + 32_000 * coupled_streams) * (khz + 16) + 32) >> 6
        });
        if !(500..=1_024_000 * channels).contains(&bitrate) {
            return Err(Error::Bitrate);
        }
        let bitrate = bitrate.min(256_000 * channels);
        let signal = if self.music {
            Some(Signal::Music)
        } else if self.speech {
            Some(Signal::Voice)
        } else {
            None
        };
        encoder.set_bitrate(Bitrate::try_from(bitrate)?);
        encoder.set_rate_control(self.rate_control());
        encoder.set_signal(signal);
        encoder.set_complexity(Complexity::saturating_from(self.comp.unwrap_or(10).into()));
        let loss = self.expect_loss.unwrap_or(0);
        encoder.set_packet_loss(PacketLoss::saturating_from(loss.into()));
        encoder.set_lsb_depth(LsbDepth::saturating_from(depth.into()));
        if self.no_phase_inv {
            encoder.set_phase_inversion(PhaseInversion::Disabled);
        }
        Ok(encoder)
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum FrameSize {
    #[value(name = "2.5")]
    Ms2_5,
    #[value(name = "5")]
    Ms5,
    #[value(name = "10")]
    Ms10,
    #[value(name = "20")]
    Ms20,
    #[value(name = "40")]
    Ms40,
    #[value(name = "60")]
    Ms60,
}

impl FrameSize {
    fn duration(self) -> FrameDuration {
        match self {
            Self::Ms2_5 => FrameDuration::Ms2_5,
            Self::Ms5 => FrameDuration::Ms5,
            Self::Ms10 => FrameDuration::Ms10,
            Self::Ms20 => FrameDuration::Ms20,
            Self::Ms40 => FrameDuration::Ms40,
            Self::Ms60 => FrameDuration::Ms60,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum RawBits {
    #[value(name = "8")]
    Eight,
    #[value(name = "16")]
    Sixteen,
    #[value(name = "24")]
    TwentyFour,
}

fn parse_delay(text: &str) -> Result<f64, String> {
    let delay = text.parse().map_err(|_| "not a number".to_owned())?;
    if (0.0..=1000.0).contains(&delay) {
        Ok(delay)
    } else {
        Err("must be from 0 to 1000".into())
    }
}

fn parse_comment(text: &str) -> Result<String, String> {
    if text.contains('=') {
        Ok(text.into())
    } else {
        Err("must have the form TAG=VALUE".into())
    }
}

/// Encodes a file and returns the number of problems.
// Upstream C: opus-tools/src/opusenc.c:main
pub(crate) fn encode(options: &Options) -> Result<u64, Error> {
    let mut comments = Comments::default();
    for comment in options.comments() {
        comments.add(comment.as_bytes())?;
    }
    let mut input = options.open_input(&mut comments)?;
    let rate = input.rate;
    if !(100..=768_000).contains(&rate) {
        return Err(Error::InputRate(rate));
    }
    if !(1..=255).contains(&input.channels) {
        return Err(Error::InputChannels(input.channels));
    }
    if let Some(speakers) = input.speakers
        && !USUAL_SPEAKERS.contains(&speakers)
    {
        let message = "is unusual, so some channels can get other speakers";
        options.warn(&format!("the channel mask {speakers:#x} {message}"));
    }
    let mix = options.input_mix(input.channels)?;
    let channels = mix
        .as_ref()
        .map_or(input.channels, InputMix::output_channels);
    // More channels were refused or mixed.
    let channels = u8::try_from(channels).unwrap_or(u8::MAX);
    let encoder = options.encoder(rate, channels, input.depth)?;
    let frame = options
        .framesize
        .map_or(FrameDuration::Ms20, FrameSize::duration);
    let serial = options.serial.unwrap_or_else(random_serial);
    let max_delay = (options.max_delay.unwrap_or(1000.0) * 48.0).floor() as u64;
    let tags = encode_tags(opurs::version(), comments, options.padding.unwrap_or(512))?;
    let output = if is_standard(&options.output) {
        clone_handle(&io::stdout())
    } else {
        File::create(&options.output)
    };
    let output = BufWriter::new(output.map_err(Error::Write)?);
    let mut stream = Stream::new(
        encoder,
        rate,
        frame,
        PageWriter::new(output, serial, max_delay),
    );
    stream.write_headers(input.gain, &tags)?;
    loop {
        // For `opusenc` an error is the end of the input.
        let pcm = input.read(frame.samples(SampleRate::Hz48000))?;
        if pcm.is_empty() {
            break;
        }
        match &mix {
            Some(mix) => stream.write(&mix.mix(&pcm))?,
            None => stream.write(&pcm)?,
        }
    }
    stream.finish()?;
    // `opusenc` reports nothing.
    if input.missing_frames() > 0 {
        let message = "samples that the header promises are missing";
        options.warn(&format!(
            "{message} ({} for each channel)",
            input.missing_frames()
        ));
        return Ok(1);
    }
    if input.is_damaged() {
        options.warn("the input is damaged, so audio can be missing");
        return Ok(1);
    }
    Ok(0)
}

/// Returns a serial number that differs from those of other files.
fn random_serial() -> u32 {
    RandomState::new().build_hasher().finish() as u32
}

/// Brings the input to the rate of the encoder.
#[derive(Debug)]
struct RateChange {
    resampler: Resampler,
    /// The last [`HISTORY`] samples of the input, for the extrapolation.
    history: Vec<f32>,
}

impl RateChange {
    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_create_callbacks_impl
    fn new(channels: usize, rate: u32) -> Self {
        Self {
            resampler: Resampler::new(channels as u8, rate, ENCODER_RATE),
            history: vec![0.0; HISTORY * channels],
        }
    }

    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_write_float
    fn resample(&mut self, pcm: &[f32]) -> Vec<f32> {
        let len = self.history.len();
        self.history.extend(pcm);
        self.history.drain(..self.history.len() - len);
        self.resampler.resample(pcm)
    }

    /// Adds the rest of the audio and at least `len` samples to `buffer`.
    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_drain
    fn finish(mut self, buffer: &mut Vec<f32>, len: usize, channels: usize) {
        let needed = buffer.len() + (len + self.resampler.output_latency()) * channels;
        extrapolate(&mut self.history, channels);
        let mut added = self.history.split_off(HISTORY * channels);
        while buffer.len() < needed {
            buffer.extend(self.resampler.resample(&added));
            added.fill(0.0);
        }
        buffer.truncate(needed);
    }
}

/// Encodes audio into the pages of a file.
#[derive(Debug)]
struct Stream<W> {
    encoder: Encoder,
    input_rate: u32,
    rate_change: Option<RateChange>,
    channels: usize,
    frame: FrameDuration,
    pre_skip: u16,
    pages: PageWriter<W>,
    buffer: Vec<f32>,
    /// The first sample in `buffer` that is not encoded yet.
    start: usize,
    /// The samples of the input at its own rate, and those of all packets.
    input_len: u64,
    position: u64,
    packet: Vec<u8>,
}

impl<W: Write> Stream<W> {
    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_create_callbacks_impl
    fn new(
        mut encoder: Encoder,
        input_rate: u32,
        frame: FrameDuration,
        pages: PageWriter<W>,
    ) -> Self {
        encoder.set_frame_duration(Some(frame));
        let max_packet_len = (1277 * 6 + 2) * usize::from(encoder.layout().streams());
        let channels = encoder.layout().channels();
        Self {
            channels,
            input_rate,
            rate_change: (input_rate != ENCODER_RATE)
                .then(|| RateChange::new(channels, input_rate)),
            pre_skip: encoder.lookahead() as u16,
            encoder,
            frame,
            pages,
            buffer: Vec::new(),
            start: 0,
            input_len: 0,
            position: 0,
            packet: vec![0; max_packet_len],
        }
    }

    // Upstream C: libopusenc/src/opusenc.c:init_stream
    fn write_headers(&mut self, gain: i16, tags: &[u8]) -> Result<(), Error> {
        let layout = self.encoder.layout();
        let head = Head {
            channels: self.channels as u8,
            pre_skip: self.pre_skip,
            input_rate: self.input_rate,
            gain,
            family: u8::from(self.channels > 2),
            streams: layout.streams(),
            coupled_streams: layout.coupled_streams(),
            mapping: layout.mapping().to_vec(),
        };
        self.pages
            .write_header(&head.encode())
            .map_err(Error::Write)?;
        self.pages.write_header(tags).map_err(Error::Write)
    }

    /// Adds samples, and encodes the frames with enough samples after them.
    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_write_float
    fn write(&mut self, pcm: &[f32]) -> Result<(), Error> {
        match &mut self.rate_change {
            Some(change) => self.buffer.extend(change.resample(pcm)),
            None => self.buffer.extend(pcm),
        }
        self.input_len += (pcm.len() / self.channels) as u64;
        while self.buffer.len() / self.channels - self.start > self.frame_len() + LOOKAHEAD {
            let len = self.encode_frame()?;
            let packet = self.packet.get(..len).unwrap_or_default();
            let written = self.pages.write_packet(packet, self.position);
            written.map_err(Error::Write)?;
        }
        // The buffer moves only once in a while, because it is long.
        if self.start > ENCODER_RATE as usize {
            self.buffer.drain(..self.start * self.channels);
            self.start = 0;
        }
        Ok(())
    }

    /// Encodes the rest of the audio.
    // Upstream C: libopusenc/src/opusenc.c:ope_encoder_drain, libopusenc/src/opusenc.c:encode_buffer
    fn finish(mut self) -> Result<(), Error> {
        let samples = self.input_len * u64::from(ENCODER_RATE);
        let end = samples.div_ceil(self.input_rate.into()) + u64::from(self.pre_skip);
        // The last frame can start just before the end.
        let len = usize::from(self.pre_skip) + self.frame_len() + 1;
        if let Some(change) = self.rate_change.take() {
            change.finish(&mut self.buffer, len, self.channels);
        } else {
            let needed = self.buffer.len() + len * self.channels;
            extrapolate(&mut self.buffer, self.channels);
            self.buffer.resize(needed, 0.0);
        }
        loop {
            self.shorten_last_frame(end);
            let len = self.encode_frame()?;
            let packet = self.packet.get(..len).unwrap_or_default();
            if self.position >= end {
                let written = self.pages.write_last_packet(packet, end);
                return written.map_err(Error::Write);
            }
            let written = self.pages.write_packet(packet, self.position);
            written.map_err(Error::Write)?;
        }
    }

    /// Uses a shorter frame for the end, but none below 20 ms.
    // Upstream C: libopusenc/src/opusenc.c:encode_buffer
    fn shorten_last_frame(&mut self, end: u64) {
        let rest = end - self.position;
        for frame in [FrameDuration::Ms20, FrameDuration::Ms40] {
            let len = frame.samples(SampleRate::Hz48000);
            if len < self.frame_len() && len as u64 >= rest {
                self.frame = frame;
                self.encoder.set_frame_duration(Some(frame));
            }
        }
    }

    fn frame_len(&self) -> usize {
        self.frame.samples(SampleRate::Hz48000)
    }

    /// Encodes the next frame into `packet`, and returns its length.
    fn encode_frame(&mut self) -> Result<usize, Error> {
        let pcm = self.buffer.get(self.start * self.channels..);
        let len = self
            .encoder
            .encode_float(pcm.unwrap_or_default(), &mut self.packet)?;
        self.start += self.frame_len();
        self.position += self.frame_len() as u64;
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signal::{hash, noise};

    #[test]
    fn the_samples_equal_those_of_libopusenc() {
        for (rate, frames, expected) in [
            (8000, 5000, 0xb712_5752_33e8_3739),
            (44_100, 300, 0x55ab_c8be_2332_36db),
            (44_100, 5000, 0x5882_c017_a2d0_940b),
            (192_000, 5000, 0xba0e_ff27_e3bd_bfd2),
        ] {
            let mut change = RateChange::new(2, rate);
            let mut buffer = change.resample(&noise(&mut 1, 0.5, 2 * frames));
            change.finish(&mut buffer, 312 + 960 + 1, 2);
            let bytes = buffer.into_iter().flat_map(f32::to_le_bytes);
            let hash = hash(&bytes.collect::<Vec<_>>());
            assert_eq!(hash, expected, "{frames} frames at {rate} Hz");
        }
    }
}
