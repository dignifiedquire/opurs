//! Fixed streams, and digests of the packets and samples that C returns for them.
//!
//! `tests/output_digests.rs` codes them with opurs, and
//! `opurs-tools/tests/output_digests_c_parity.rs` also with C, both at arch level 0.
//! `opurs-tools/tests/shipped_c_parity.rs` compares streams at the highest level.
//!
//! The including module has the library as `codec`, and the function `force_mode`, because the public
//! API cannot force a mode.

#![allow(
    dead_code,
    reason = "the test without C reads only the results of the calls"
)]

#[cfg(any(feature = "qext", feature = "dred", feature = "osce"))]
use std::any::Any;

#[cfg(feature = "osce")]
use super::codec::OsceBwe;
#[cfg(feature = "qext")]
use super::codec::Qext;
#[cfg(feature = "dred")]
use super::codec::{
    DredDuration,
    dred::{Dred, DredDecoder, Processing},
};
use super::{
    codec::{
        Application, Arithmetic, Bandwidth, Bitrate, Channels, Complexity, Decoder, Dtx, Encoder,
        InbandFec, Input, Mode, PacketLoss, RateControl, SampleRate, custom,
        multistream::{self, MappingFamily},
        projection,
    },
    force_mode,
};

/// Room for the largest packet of the streams.
pub(crate) const MAX_PACKET: u16 = 7000;

const SAMPLE_RATES: [SampleRate; 5] = [
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
];

/// Half the range of the phases and of the random numbers.
const HALF_RANGE: f32 = 2_147_483_648.0;

const FORMATS: [Format; 3] = [Format::I16, Format::I24, Format::F32];

/// The parts of the audio, of 100 ms each. The pause is long enough for DTX.
const SOUNDS: [Sound; 16] = {
    use Sound::{Chord, Hiss, Loud, Silence, Voice};
    [
        Voice, Voice, Voice, Hiss, Voice, Voice, Silence, Silence, Silence, Silence, Silence,
        Voice, Chord, Chord, Loud, Voice,
    ]
};

/// A number of streams with the digest of each.
pub(crate) struct Group {
    pub(crate) streams: Vec<Stream>,
    pub(crate) digests: &'static [u32],
}

/// A sample format of the API.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Format {
    I16,
    I24,
    F32,
}

/// Interleaved samples in a format of the API.
#[derive(Clone, Debug)]
pub(crate) enum Pcm {
    I16(Vec<i16>),
    I24(Vec<i32>),
    F32(Vec<f32>),
}

impl Pcm {
    fn silence(format: Format, len: usize) -> Self {
        match format {
            Format::I16 => Self::I16(vec![0; len]),
            Format::I24 => Self::I24(vec![0; len]),
            Format::F32 => Self::F32(vec![0.0; len]),
        }
    }

    /// Converts samples between -1 and 1. Integers saturate.
    fn new(samples: Vec<f32>, format: Format) -> Self {
        match format {
            Format::I16 => Self::I16(samples.iter().map(|x| (x * 32768.0) as i16).collect()),
            Format::I24 => Self::I24(
                samples
                    .iter()
                    .map(|x| (x.clamp(-1.0, 1.0) * 8_388_607.0) as i32)
                    .collect(),
            ),
            Format::F32 => Self::F32(samples),
        }
    }
}

/// The channels of a stream, and how it codes them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Coding {
    Single(Channels),
    Multistream(u8, MappingFamily),
}

/// A setting of an encoder.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Setting {
    Bitrate(i32),
    Complexity(u8),
    RateControl(RateControl),
    InbandFec(InbandFec),
    PacketLoss(u8),
    Dtx(Dtx),
    MaxBandwidth(Bandwidth),
    /// Forces the coding mode, on a single stream only.
    ///
    /// SILK at more than 8 kHz of bandwidth becomes hybrid.
    Mode(Mode),
    #[cfg(feature = "qext")]
    Qext(Qext),
    #[cfg(feature = "dred")]
    DredDuration(u8),
}

/// The part of the audio that a decoder returns for a packet.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Part {
    /// The audio of the packet.
    Audio,
    /// The audio before the packet, from its FEC data.
    Fec,
    /// The audio before the packet at a sample rate, from its DRED data.
    #[cfg(feature = "dred")]
    Dred(SampleRate),
}

/// A call of an encoder or decoder, with its result.
#[derive(Clone, Debug)]
pub(crate) enum Call {
    Set(Setting),
    Encode {
        pcm: Pcm,
        packet: Vec<u8>,
    },
    /// Decodes a packet, or conceals a loss if it is empty.
    Decode {
        packet: Vec<u8>,
        part: Part,
        format: Format,
        frame_len: usize,
        pcm: Pcm,
    },
}

/// Audio and the way to code it.
#[derive(Clone, Debug)]
pub(crate) struct Stream {
    pub(crate) application: Application,
    pub(crate) coding: Coding,
    pub(crate) input_rate: SampleRate,
    pub(crate) output_rate: SampleRate,
    /// The channels of the decoder of a single stream.
    pub(crate) output_channels: Channels,
    /// The complexity of the decoder of a single stream. Its neural features depend on it.
    pub(crate) decoder_complexity: u8,
    #[cfg(feature = "osce")]
    pub(crate) osce_bwe: OsceBwe,
    input_format: Format,
    output_format: Format,
    /// The frame duration in units of 2.5 ms.
    frame_units: usize,
    /// The settings, each with the frame it starts at.
    settings: Vec<(usize, Setting)>,
}

impl Stream {
    /// Returns the stream of `index` in a group, whose other properties differ from its neighbors.
    fn new(application: Application, coding: Coding, index: usize) -> Self {
        Self {
            application,
            coding,
            input_rate: SAMPLE_RATES[4 - index % 5],
            output_rate: SAMPLE_RATES[4 - 2 * index % 5],
            output_channels: [Channels::Stereo, Channels::Mono][index / 2 % 2],
            decoder_complexity: 0,
            #[cfg(feature = "osce")]
            osce_bwe: OsceBwe::Disabled,
            input_format: FORMATS[index % 3],
            output_format: FORMATS[2 - index / 2 % 3],
            frame_units: 8,
            settings: Vec::new(),
        }
    }

    fn set(&mut self, setting: Setting) {
        self.settings.push((0, setting));
    }

    fn input_channels(&self) -> u8 {
        match self.coding {
            Coding::Single(Channels::Mono) => 1,
            Coding::Single(Channels::Stereo) => 2,
            Coding::Multistream(channels, _) => channels,
        }
    }

    fn render(&self) -> Vec<Pcm> {
        let mut renderers: Vec<_> = (0..u32::from(self.input_channels()))
            .map(|channel| Renderer::new(self.input_rate, channel))
            .collect();
        let frame_len = self.input_rate as usize / 400 * self.frame_units;
        let frames = SOUNDS.len() * 40 / self.frame_units;
        (0..frames)
            .map(|_| {
                let samples = (0..frame_len)
                    .flat_map(|_| {
                        renderers
                            .iter_mut()
                            .map(Renderer::render)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                Pcm::new(samples, self.input_format)
            })
            .collect()
    }

    fn create<A: Arithmetic>(&self, arithmetic: A) -> (AnyEncoder<A>, AnyDecoder<A>) {
        let (input_rate, output_rate) = (self.input_rate, self.output_rate);
        match self.coding {
            Coding::Single(channels) => {
                let encoder =
                    Encoder::with_arithmetic(arithmetic, input_rate, channels, self.application)
                        .unwrap();
                let mut decoder =
                    Decoder::with_arithmetic(arithmetic, output_rate, self.output_channels)
                        .unwrap();
                decoder.set_complexity(self.decoder_complexity.try_into().unwrap());
                #[cfg(feature = "osce")]
                if let OsceBwe::Enabled = self.osce_bwe {
                    as_float::<Decoder>(&mut decoder).set_osce_bwe(self.osce_bwe);
                }
                (
                    AnyEncoder::Single(Box::new(encoder)),
                    AnyDecoder::Single(Box::new(decoder)),
                )
            }
            Coding::Multistream(channels, family @ MappingFamily::AmbisonicsProjection) => {
                let encoder = projection::Encoder::with_arithmetic(
                    arithmetic,
                    input_rate,
                    channels,
                    family,
                    self.application,
                )
                .unwrap();
                let matrix = encoder.demixing_matrix();
                let decoder = projection::Decoder::with_arithmetic(
                    arithmetic,
                    output_rate,
                    encoder.layout(),
                    &matrix,
                )
                .unwrap();
                (
                    AnyEncoder::Projection(Box::new(encoder)),
                    AnyDecoder::Projection(Box::new(decoder)),
                )
            }
            Coding::Multistream(channels, family) => {
                let encoder = multistream::Encoder::surround_with_arithmetic(
                    arithmetic,
                    input_rate,
                    channels,
                    family,
                    self.application,
                )
                .unwrap();
                let decoder = multistream::Decoder::with_arithmetic(
                    arithmetic,
                    output_rate,
                    encoder.layout(),
                )
                .unwrap();
                (
                    AnyEncoder::Multistream(Box::new(encoder)),
                    AnyDecoder::Multistream(Box::new(decoder)),
                )
            }
        }
    }

    /// Encodes the audio, loses some packets and decodes the others.
    pub(crate) fn run<A: Arithmetic>(&self, arithmetic: A) -> Vec<Call> {
        let (mut encoder, mut decoder) = self.create(arithmetic);
        let mut calls = Vec::new();
        let mut packets = Vec::new();
        for (index, pcm) in self.render().into_iter().enumerate() {
            for &(_, setting) in self.settings.iter().filter(|(frame, _)| *frame == index) {
                encoder.set(setting);
                calls.push(Call::Set(setting));
            }
            let packet = encoder.encode(&pcm);
            packets.push(packet.clone());
            calls.push(Call::Encode { pcm, packet });
        }

        let has_fec = self
            .settings
            .iter()
            .any(|(_, setting)| matches!(setting, Setting::InbandFec(InbandFec::Enabled)));
        #[cfg(feature = "dred")]
        let has_dred = self
            .settings
            .iter()
            .any(|(_, setting)| matches!(setting, Setting::DredDuration(_)));
        let frame_len = self.output_rate as usize / 400 * self.frame_units;
        let channels = match self.coding {
            Coding::Single(_) => self.output_channels as usize,
            Coding::Multistream(channels, _) => usize::from(channels),
        };
        let is_lost = |index| matches!(index % 13, 3 | 7 | 8);
        for (index, packet) in packets.iter().enumerate() {
            let (packet, part) = match packets.get(index + 1) {
                _ if !is_lost(index) => (packet.clone(), Part::Audio),
                Some(next) if has_fec && !is_lost(index + 1) => (next.clone(), Part::Fec),
                #[cfg(feature = "dred")]
                Some(next) if has_dred && !is_lost(index + 1) => {
                    (next.clone(), Part::Dred(self.output_rate))
                }
                _ => (Vec::new(), Part::Audio),
            };
            let (format, len) = (self.output_format, frame_len * channels);
            let pcm = match part {
                _ if packet.is_empty() => decoder.decode(Input::Lost, format, len),
                Part::Audio => decoder.decode(Input::Packet(&packet), format, len),
                Part::Fec => decoder.decode(Input::Fec(&packet), format, len),
                #[cfg(feature = "dred")]
                Part::Dred(rate) => decoder.decode_dred(&packet, rate, format, len),
            };
            calls.push(Call::Decode {
                packet,
                part,
                format,
                frame_len,
                pcm,
            });
        }
        calls
    }
}

#[derive(Clone, Copy)]
enum Sound {
    Silence,
    /// Pulses through a low pass, like a vowel.
    Voice,
    /// Noise at a low level, like a fricative.
    Hiss,
    /// Tones that differ between the channels.
    Chord,
    /// Noise above full scale.
    Loud,
}

/// Renders the audio of a channel.
///
/// It does not call `sin`, whose result depends on the platform.
struct Renderer {
    sample_rate: u32,
    channel: u32,
    time: u32,
    pitch_phase: u32,
    low_pass: [f32; 2],
    tone_phases: [u32; 3],
    seed: u32,
}

impl Renderer {
    fn new(sample_rate: SampleRate, channel: u32) -> Self {
        Self {
            sample_rate: sample_rate as u32,
            channel,
            time: 0,
            pitch_phase: 0,
            low_pass: [0.0; 2],
            tone_phases: [0; 3],
            seed: 0x2545_f491 ^ channel,
        }
    }

    /// Returns the next sample. Those of [`Sound::Loud`] exceed the range from -1 to 1.
    fn render(&mut self) -> f32 {
        let part = self.time / (self.sample_rate / 10);
        self.time += 1;
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        let noise = self.seed.cast_signed() as f32 / HALF_RANGE;
        // The phases wrap around once per period.
        let step = |hz: u32| u32::MAX / self.sample_rate * hz;

        let (phase, is_pulse) = self.pitch_phase.overflowing_add(step(110 + 7 * (part % 5)));
        self.pitch_phase = phase;
        let pulse = if is_pulse { 1.0 } else { 0.0 };
        self.low_pass[0] = 0.875 * self.low_pass[0] + pulse;
        self.low_pass[1] = 0.875 * self.low_pass[1] + self.low_pass[0];

        let mut chord = 0.0;
        for (phase, hz) in self.tone_phases.iter_mut().zip([440, 554, 3300]) {
            *phase = phase.wrapping_add(step(hz + 9 * self.channel));
            // A parabola in each half of the period comes close to a sine.
            let x = phase.cast_signed() as f32 / HALF_RANGE;
            chord += 4.0 * x * (1.0 - x.abs());
        }

        match SOUNDS[part as usize % SOUNDS.len()] {
            Sound::Silence => 0.0,
            Sound::Voice => {
                (0.125 + 0.0625 * (self.channel % 2) as f32) * self.low_pass[1] + 0.004 * noise
            }
            Sound::Hiss => 0.0625 * noise,
            Sound::Chord => 0.25 * chord,
            Sound::Loud => 1.5 * noise,
        }
    }
}

/// Calls the same method on each kind of encoder or decoder.
macro_rules! on_each {
    ($coder:expr, $kind:ident, $name:ident => $call:expr) => {
        match $coder {
            $kind::Single($name) => $call,
            $kind::Multistream($name) => $call,
            $kind::Projection($name) => $call,
        }
    };
}

/// Returns a codec as the one with [`Float`](super::codec::Float), which has more controls.
#[cfg(any(feature = "qext", feature = "dred", feature = "osce"))]
fn as_float<T: 'static>(codec: &mut dyn Any) -> &mut T {
    codec
        .downcast_mut()
        .expect("the stream needs floating point")
}

enum AnyEncoder<A: Arithmetic> {
    Single(Box<Encoder<A>>),
    Multistream(Box<multistream::Encoder<A>>),
    Projection(Box<projection::Encoder<A>>),
}

impl<A: Arithmetic> AnyEncoder<A> {
    fn set(&mut self, setting: Setting) {
        match setting {
            Setting::Bitrate(bitrate) => {
                let bitrate = Bitrate::try_from(bitrate).unwrap();
                on_each!(self, Self, encoder => encoder.set_bitrate(bitrate));
            }
            Setting::Complexity(complexity) => {
                let complexity = Complexity::try_from(complexity).unwrap();
                on_each!(self, Self, encoder => encoder.set_complexity(complexity));
            }
            Setting::RateControl(rate_control) => {
                on_each!(self, Self, encoder => encoder.set_rate_control(rate_control));
            }
            Setting::InbandFec(fec) => {
                on_each!(self, Self, encoder => encoder.set_inband_fec(fec));
            }
            Setting::PacketLoss(percent) => {
                let loss = PacketLoss::try_from(percent).unwrap();
                on_each!(self, Self, encoder => encoder.set_packet_loss(loss));
            }
            Setting::Dtx(dtx) => on_each!(self, Self, encoder => encoder.set_dtx(dtx)),
            Setting::MaxBandwidth(bandwidth) => {
                on_each!(self, Self, encoder => encoder.set_max_bandwidth(bandwidth));
            }
            Setting::Mode(mode) => match self {
                Self::Single(encoder) => force_mode(encoder, mode),
                _ => panic!("only a single stream can have a forced mode"),
            },
            #[cfg(feature = "qext")]
            Setting::Qext(qext) => match self {
                Self::Single(encoder) => as_float::<Encoder>(&mut **encoder).set_qext(qext),
                Self::Multistream(encoder) => {
                    as_float::<multistream::Encoder>(&mut **encoder).set_qext(qext);
                }
                Self::Projection(encoder) => {
                    as_float::<projection::Encoder>(&mut **encoder).set_qext(qext);
                }
            },
            #[cfg(feature = "dred")]
            Setting::DredDuration(duration) => match self {
                Self::Single(encoder) => {
                    as_float::<Encoder>(&mut **encoder)
                        .set_dred_duration(DredDuration::try_from(duration).unwrap());
                }
                _ => panic!("only a single stream can have DRED data"),
            },
        }
    }

    fn encode(&mut self, pcm: &Pcm) -> Vec<u8> {
        let mut packet = vec![0; usize::from(MAX_PACKET)];
        let len = on_each!(self, Self, encoder => match pcm {
            Pcm::I16(pcm) => encoder.encode(pcm, &mut packet),
            Pcm::I24(pcm) => encoder.encode24(pcm, &mut packet),
            Pcm::F32(pcm) => encoder.encode_float(pcm, &mut packet),
        });
        packet.truncate(len.unwrap());
        packet
    }
}

enum AnyDecoder<A: Arithmetic> {
    Single(Box<Decoder<A>>),
    Multistream(Box<multistream::Decoder<A>>),
    Projection(Box<projection::Decoder<A>>),
}

impl<A: Arithmetic> AnyDecoder<A> {
    /// Decodes `len` interleaved samples.
    fn decode(&mut self, input: Input<'_>, format: Format, len: usize) -> Pcm {
        let mut pcm = Pcm::silence(format, len);
        on_each!(self, Self, decoder => match &mut pcm {
            Pcm::I16(pcm) => decoder.decode(input, pcm),
            Pcm::I24(pcm) => decoder.decode24(input, pcm),
            Pcm::F32(pcm) => decoder.decode_float(input, pcm),
        })
        .unwrap();
        pcm
    }

    /// Decodes the `len` interleaved samples before `packet`, silence if it has no DRED data.
    #[cfg(feature = "dred")]
    fn decode_dred(&mut self, packet: &[u8], rate: SampleRate, format: Format, len: usize) -> Pcm {
        let Self::Single(decoder) = self else {
            panic!("only a single stream can have DRED data");
        };
        let decoder = as_float::<Decoder>(&mut **decoder);
        let offset = len / decoder.channels() as usize;
        let mut dred = Dred::new();
        let span = DredDecoder::new()
            .unwrap()
            .parse(packet, offset, rate, Processing::Now, &mut dred)
            .unwrap();
        let mut pcm = Pcm::silence(format, len);
        if span.available > 0 {
            match &mut pcm {
                Pcm::I16(pcm) => decoder.decode_dred(&dred, offset, pcm),
                Pcm::I24(pcm) => decoder.decode_dred24(&dred, offset, pcm),
                Pcm::F32(pcm) => decoder.decode_dred_float(&dred, offset, pcm),
            }
            .unwrap();
        }
        pcm
    }
}

/// Returns the FNV-1a hash of all packets and decoded samples.
pub(crate) fn digest(calls: &[Call]) -> u32 {
    let mut hash = 0x811c_9dc5;
    let mut add = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        }
    };
    for call in calls {
        match call {
            Call::Set(_) => {}
            Call::Encode { packet, .. } => {
                add(&(packet.len() as u32).to_le_bytes());
                add(packet);
            }
            Call::Decode { pcm, .. } => match pcm {
                Pcm::I16(pcm) => pcm.iter().for_each(|x| add(&x.to_le_bytes())),
                Pcm::I24(pcm) => pcm.iter().for_each(|x| add(&x.to_le_bytes())),
                Pcm::F32(pcm) => pcm.iter().for_each(|x| add(&x.to_le_bytes())),
            },
        }
    }
    hash
}

/// Returns a stream in `mode` for each complexity.
fn mode_streams(mode: Mode) -> Vec<Stream> {
    // Hybrid frames need more than 8 kHz of bandwidth, and only CELT has frames below 10 ms.
    let (input_rates, frame_units, bitrates) = match mode {
        Mode::SilkOnly => (
            &SAMPLE_RATES[..],
            [8, 4, 24, 16, 48],
            [24_000, 9_000, 40_000],
        ),
        Mode::Hybrid => (
            &SAMPLE_RATES[3..],
            [8, 4, 16, 8, 24],
            [40_000, 28_000, 64_000],
        ),
        Mode::CeltOnly => (
            &SAMPLE_RATES[..],
            [8, 1, 4, 2, 16],
            [96_000, 32_000, 256_000],
        ),
    };
    let silk_bandwidths = [
        Bandwidth::Wideband,
        Bandwidth::Mediumband,
        Bandwidth::Narrowband,
    ];
    let rate_controls = [
        RateControl::Vbr,
        RateControl::Cbr,
        RateControl::ConstrainedVbr,
    ];
    (0..=10)
        .map(|complexity| {
            let index = usize::from(complexity);
            let channels = [Channels::Stereo, Channels::Mono][index % 2];
            let application = [Application::Audio, Application::Voip][index / 2 % 2];
            let mut stream = Stream::new(application, Coding::Single(channels), index);
            stream.input_rate = input_rates[input_rates.len() - 1 - index % input_rates.len()];
            stream.frame_units = frame_units[index % 5];
            stream.set(Setting::Mode(mode));
            if mode == Mode::SilkOnly {
                stream.set(Setting::MaxBandwidth(silk_bandwidths[index % 3]));
            }
            stream.set(Setting::Complexity(complexity));
            stream.set(Setting::Bitrate(bitrates[index % 3]));
            stream.set(Setting::RateControl(rate_controls[index / 2 % 3]));
            if index.is_multiple_of(3) {
                stream.set(Setting::InbandFec(InbandFec::Enabled));
                stream.set(Setting::PacketLoss(20));
            }
            if index % 4 < 2 {
                stream.set(Setting::Dtx(Dtx::Enabled));
            }
            stream
        })
        .collect()
}

/// Returns streams that change between the modes every 80 ms.
fn mode_change_streams() -> Vec<Stream> {
    let changes = [
        (Mode::SilkOnly, Bandwidth::Wideband, 20_000),
        (Mode::Hybrid, Bandwidth::Fullband, 40_000),
        (Mode::CeltOnly, Bandwidth::Fullband, 80_000),
        (Mode::SilkOnly, Bandwidth::Narrowband, 14_000),
        (Mode::CeltOnly, Bandwidth::Wideband, 48_000),
        (Mode::Hybrid, Bandwidth::Superwideband, 32_000),
    ];
    (0..4)
        .map(|index| {
            let channels = [Channels::Stereo, Channels::Mono][index % 2];
            let mut stream = Stream::new(Application::Audio, Coding::Single(channels), index);
            stream.input_rate = [SampleRate::Hz48000, SampleRate::Hz24000][index / 2];
            stream.frame_units = [8, 4, 4, 8][index];
            stream.set(Setting::Complexity([10, 5, 0, 8][index]));
            let frames = 32 / stream.frame_units;
            for (step, (mode, bandwidth, bitrate)) in changes.iter().cycle().take(20).enumerate() {
                stream.settings.extend([
                    (frames * step, Setting::Mode(*mode)),
                    (frames * step, Setting::MaxBandwidth(*bandwidth)),
                    (frames * step, Setting::Bitrate(*bitrate)),
                ]);
            }
            stream
        })
        .collect()
}

/// Returns a stream for each application, where the encoder chooses the mode.
fn application_streams() -> Vec<Stream> {
    let applications = [
        Application::Voip,
        Application::Audio,
        Application::RestrictedLowDelay,
        Application::RestrictedSilk,
        Application::RestrictedCelt,
    ];
    applications
        .into_iter()
        .enumerate()
        .map(|(index, application)| {
            let mut stream = Stream::new(application, Coding::Single(Channels::Stereo), index);
            stream.set(Setting::Bitrate(
                [24_000, 48_000, 96_000, 32_000, 64_000][index],
            ));
            stream
        })
        .collect()
}

/// Returns a stream in each mode for each complexity, without forcing the mode.
fn complexity_streams() -> Vec<Stream> {
    // The restricted applications have a single mode, and most speech at 36 kb/s is hybrid.
    let modes = [
        (
            Application::RestrictedSilk,
            [8, 4, 16],
            [12_000, 24_000, 40_000],
        ),
        (Application::Voip, [8, 4, 16], [36_000; 3]),
        (
            Application::RestrictedCelt,
            [8, 1, 4],
            [48_000, 96_000, 160_000],
        ),
    ];
    modes
        .into_iter()
        .flat_map(|(application, frame_units, bitrates)| {
            (0..=10).map(move |complexity| {
                let index = usize::from(complexity);
                let channels = [Channels::Stereo, Channels::Mono][index % 2];
                let mut stream = Stream::new(application, Coding::Single(channels), index);
                stream.input_rate = SampleRate::Hz48000;
                stream.frame_units = frame_units[index % 3];
                stream.set(Setting::Complexity(complexity));
                stream.set(Setting::Bitrate(bitrates[index / 3 % 3]));
                if index.is_multiple_of(2) {
                    stream.set(Setting::InbandFec(InbandFec::Enabled));
                    stream.set(Setting::PacketLoss(20));
                }
                stream
            })
        })
        .collect()
}

/// Returns multistream and projection streams.
fn multichannel_streams() -> Vec<Stream> {
    let layouts = [
        (6, MappingFamily::Vorbis, 256_000),
        (3, MappingFamily::Vorbis, 64_000),
        (4, MappingFamily::Ambisonics, 128_000),
        (4, MappingFamily::AmbisonicsProjection, 160_000),
        (3, MappingFamily::Discrete, 60_000),
    ];
    layouts
        .into_iter()
        .enumerate()
        .map(|(index, (channels, family, bitrate))| {
            let coding = Coding::Multistream(channels, family);
            let mut stream = Stream::new(Application::Audio, coding, index);
            stream.set(Setting::Bitrate(bitrate));
            stream
        })
        .collect()
}

/// Returns streams at 96 kHz with the quality extension.
#[cfg(feature = "qext")]
fn qext_streams() -> Vec<Stream> {
    [Channels::Stereo, Channels::Mono]
        .into_iter()
        .enumerate()
        .map(|(index, channels)| {
            let mut stream = Stream::new(Application::Audio, Coding::Single(channels), index);
            stream.input_rate = SampleRate::Hz96000;
            stream.output_rate = SampleRate::Hz96000;
            stream.input_format = Format::F32;
            stream.set(Setting::Bitrate([400_000, 256_000][index]));
            stream.set(Setting::Qext(Qext::Enabled));
            stream
        })
        .collect()
}

/// Returns a stream for each neural feature, with the models compiled in.
#[cfg(all(
    feature = "builtin-weights",
    any(feature = "deep-plc", feature = "osce")
))]
fn neural_streams() -> Vec<Stream> {
    let features = [
        #[cfg(feature = "deep-plc")]
        (Application::Audio, 5, vec![Setting::Bitrate(32_000)]),
        #[cfg(feature = "dred")]
        (
            Application::Voip,
            0,
            vec![
                Setting::Bitrate(48_000),
                Setting::PacketLoss(20),
                Setting::DredDuration(48),
            ],
        ),
        #[cfg(feature = "osce")]
        (
            Application::RestrictedSilk,
            7,
            vec![Setting::Bitrate(16_000)],
        ),
    ];
    features
        .into_iter()
        .map(|(application, decoder_complexity, settings)| {
            let mut stream = Stream::new(application, Coding::Single(Channels::Mono), 0);
            stream.decoder_complexity = decoder_complexity;
            #[cfg(feature = "osce")]
            {
                stream.osce_bwe = OsceBwe::Enabled;
            }
            for setting in settings {
                stream.set(setting);
            }
            stream
        })
        .collect()
}

pub(crate) fn silk() -> Group {
    Group {
        streams: mode_streams(Mode::SilkOnly),
        digests: if cfg!(feature = "qext") {
            &[
                4196609263, 1481188230, 3022892672, 1887487287, 3127748586, 3543895101, 272778736,
                320416941, 4242102216, 2302931359, 2824155388,
            ]
        } else {
            &[
                4265277279, 1481188230, 3022892672, 1887487287, 3127748586, 3543895101, 272778736,
                320416941, 4242102216, 2302931359, 2824155388,
            ]
        },
    }
}

pub(crate) fn hybrid() -> Group {
    Group {
        streams: mode_streams(Mode::Hybrid),
        digests: if cfg!(feature = "qext") {
            &[
                587918653, 3244081788, 1157716124, 135497582, 3320148774, 2286897910, 3740996912,
                3920547396, 1421836455, 1099315310, 1496763455,
            ]
        } else {
            &[
                4208779635, 1748701653, 772851837, 707167344, 3320148774, 3939322273, 3740996912,
                2965960217, 1556184176, 2523459220, 4200867265,
            ]
        },
    }
}

pub(crate) fn celt() -> Group {
    Group {
        streams: mode_streams(Mode::CeltOnly),
        digests: if cfg!(feature = "qext") {
            &[
                2971602954, 2422442781, 388582361, 3635681918, 727494823, 2521948345, 2272036025,
                3351600088, 413611032, 1190987458, 482685635,
            ]
        } else {
            &[
                1904164126, 2319460781, 197545031, 1121686393, 282791575, 3018402899, 2129023555,
                3009571404, 577640149, 4263436841, 2492190196,
            ]
        },
    }
}

pub(crate) fn mode_changes() -> Group {
    Group {
        streams: mode_change_streams(),
        digests: if cfg!(feature = "qext") {
            &[2068235819, 330173093, 1051844892, 1655217707]
        } else {
            &[605823724, 233643900, 3701924720, 1365384846]
        },
    }
}

pub(crate) fn applications() -> Group {
    Group {
        streams: application_streams(),
        digests: if cfg!(feature = "qext") {
            &[4220493233, 2840870418, 1431609301, 3412297670, 169196030]
        } else {
            &[877654091, 2288632248, 1803277315, 3412297670, 3763470752]
        },
    }
}

pub(crate) fn multichannel() -> Group {
    Group {
        streams: multichannel_streams(),
        digests: if cfg!(feature = "qext") {
            &[86425223, 920583377, 3738748425, 442427633, 3227539782]
        } else {
            &[1074278111, 465030417, 295296100, 3265051593, 1482331380]
        },
    }
}

/// Codes the audio of the first stream with the encoder and decoder of the custom modes.
pub(crate) fn run_custom<A: Arithmetic>(arithmetic: A) -> Vec<Call> {
    let (rate, channels) = (SampleRate::Hz48000, Channels::Stereo);
    let mut encoder = custom::Encoder::with_arithmetic(arithmetic, rate, channels).unwrap();
    let mut decoder = custom::Decoder::with_arithmetic(arithmetic, rate, channels).unwrap();
    let mut calls = Vec::new();
    for pcm in public_api()[0].render() {
        let Pcm::I16(input) = &pcm else {
            unreachable!("the first stream has 16-bit samples");
        };
        let mut packet = vec![0; 160];
        let len = encoder.encode(input, &mut packet).unwrap();
        packet.truncate(len);
        let mut output = vec![0.0; input.len()];
        let frame_len = decoder
            .decode_float(Input::Packet(&packet), &mut output)
            .unwrap();
        calls.push(Call::Encode {
            pcm,
            packet: packet.clone(),
        });
        calls.push(Call::Decode {
            packet,
            part: Part::Audio,
            format: Format::F32,
            frame_len,
            pcm: Pcm::F32(output),
        });
    }
    calls
}

/// Returns the streams that need only the public API.
pub(crate) fn public_api() -> Vec<Stream> {
    let mut streams = application_streams();
    streams.extend(multichannel_streams());
    streams.extend(complexity_streams());
    #[cfg(feature = "qext")]
    streams.extend(qext_streams());
    #[cfg(all(
        feature = "builtin-weights",
        any(feature = "deep-plc", feature = "osce")
    ))]
    streams.extend(neural_streams());
    streams
}

#[cfg(feature = "qext")]
pub(crate) fn qext() -> Group {
    Group {
        streams: qext_streams(),
        digests: &[1830646133, 3138957816],
    }
}
