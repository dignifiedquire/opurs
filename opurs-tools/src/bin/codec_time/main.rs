//! Codes a test clip with opurs or libopus, and measures the time.

#![allow(
    unsafe_code,
    reason = "calls the C reference library and counters of the system"
)]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

mod counter;

use std::{
    error::Error as _,
    f32::consts::TAU,
    ffi::{CStr, c_char, c_int, c_void},
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    iter,
    path::{Path, PathBuf},
    process::ExitCode,
    ptr,
};

use clap::{Args, Parser, Subcommand, ValueEnum};
use libloading::Library;
use libopus_sys::{
    self as c, OpusDecoder, OpusEncoder, OpusMSDecoder, OpusMSEncoder, opus_decode,
    opus_decoder_create, opus_decoder_ctl, opus_encode, opus_encoder_create, opus_encoder_ctl,
    opus_get_version_string, opus_multistream_decode, opus_multistream_decoder_create,
    opus_multistream_decoder_ctl, opus_multistream_encode, opus_multistream_encoder_ctl,
    opus_multistream_surround_encoder_create, opus_projection_ambisonics_encoder_create,
    opus_projection_decode, opus_projection_decoder_create, opus_projection_decoder_ctl,
    opus_projection_encode, opus_projection_encoder_ctl,
};
use opurs::internals::{ResamplerState, ResamplerUser, SilkError, select_arch};
use opurs_shipped::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, InbandFec, Input, Mode,
    PacketLoss, RateControl, SampleRate,
    multistream::{self, Layout, MappingFamily},
    packet::Packet,
    projection::{self, DemixingMatrix},
};
use thiserror::Error;

use crate::counter::{Cost, CounterError, measure};

/// The sample rate of the test vectors.
const SAMPLE_RATE: usize = 48000;
const MAX_PACKET: usize = 4000;
const CLIP_SECONDS: usize = 5;
const CLIP_START: usize = 5 * SAMPLE_RATE;
const CLIP_LEN: usize = CLIP_SECONDS * SAMPLE_RATE;
/// Expected packet loss of the signal with FEC.
const LOST_PERCENT: u8 = 20;
/// Samples by which the channels of a mix are delayed.
const MIX_DELAY: usize = 576;

/// Codes 5 seconds of audio with opurs or libopus, and measures the wall-clock time.
///
/// It also counts the CPU cycles and instructions. Linux counts them in user mode. On macOS they
/// include the kernel, and the cycles are an estimate: the cycles for each instruction on the
/// performance cores, times all instructions.
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    implementation: Implementation,
}

#[derive(Subcommand)]
enum Implementation {
    /// Runs opurs.
    Opurs(Run),
    /// Runs libopus.
    Libopus {
        /// Shared library to load libopus from. The default is the linked libopus.
        #[arg(long)]
        library: Option<PathBuf>,
        #[command(flatten)]
        run: Run,
    },
}

#[derive(Args)]
struct Run {
    operation: Operation,
    signal: Signal,
    /// Complexity of the encoder or decoder. A decoder's packets come from opurs at 10.
    complexity: u8,
    /// Times the clip is coded while the time is measured, after a pass for the output. With 0
    /// the program needs no counters.
    #[arg(long, default_value_t = 20)]
    passes: u32,
    /// Directory of the IETF test vectors.
    #[arg(long, default_value = "opus_newvectors")]
    vectors: PathBuf,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Operation {
    Encode,
    /// Encodes with 480 ms of DRED at 10 percent expected loss.
    #[cfg(feature = "dred")]
    EncodeDred,
    Decode,
    /// Decodes with every fifth packet lost, and recovers it if the signal has FEC.
    DecodeLossy,
    /// Decodes with the OSCE bandwidth extension.
    #[cfg(feature = "osce")]
    DecodeBwe,
}

impl Operation {
    /// Returns true if only mono and stereo codecs have the operation.
    fn is_single_stream(self) -> bool {
        match self {
            #[cfg(feature = "dred")]
            Self::EncodeDred => true,
            #[cfg(feature = "osce")]
            Self::DecodeBwe => true,
            Self::Encode | Self::Decode | Self::DecodeLossy => false,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Signal {
    /// Mono speech at 12 kbps.
    Voice12k,
    /// Mono speech at 32 kbps.
    Voice32k,
    /// Mono speech at 32 kbps in frames of 10 ms.
    #[value(name = "voice10ms")]
    Voice10ms,
    /// Mono speech at 32 kbps with in-band FEC for 20 percent loss.
    VoiceFec,
    /// Mono speech at 16 kbps, sampled at 16 kHz.
    #[value(name = "voice16khz")]
    Voice16khz,
    /// Stereo music at 64 kbps.
    Music64k,
    /// Stereo music at 128 kbps.
    Music128k,
    /// Stereo music at 128 kbps with a constant bitrate.
    MusicCbr,
    /// Stereo music at 128 kbps with low delay, in frames of 5 ms.
    MusicLowDelay,
    /// 5.1 music at 256 kbps.
    Surround,
    /// First-order ambisonics at 192 kbps with the projection API.
    Ambisonics,
}

impl Signal {
    fn settings(self) -> Settings {
        let voice = Settings {
            sample_rate: SampleRate::Hz48000,
            channels: 1,
            frame_size: 960,
            bitrate: 32_000,
            application: Application::Voip,
            rate_control: RateControl::ConstrainedVbr,
            fec: InbandFec::Disabled,
            mode: Mode::Hybrid,
        };
        let music = Settings {
            channels: 2,
            bitrate: 128_000,
            application: Application::Audio,
            mode: Mode::CeltOnly,
            ..voice
        };
        match self {
            Self::Voice12k => Settings {
                bitrate: 12_000,
                mode: Mode::SilkOnly,
                ..voice
            },
            Self::Voice32k => voice,
            Self::Voice10ms => Settings {
                frame_size: 480,
                ..voice
            },
            Self::VoiceFec => Settings {
                fec: InbandFec::Enabled,
                ..voice
            },
            Self::Voice16khz => Settings {
                sample_rate: SampleRate::Hz16000,
                frame_size: 320,
                bitrate: 16_000,
                mode: Mode::SilkOnly,
                ..voice
            },
            Self::Music64k => Settings {
                bitrate: 64_000,
                ..music
            },
            Self::Music128k => music,
            Self::MusicCbr => Settings {
                rate_control: RateControl::Cbr,
                ..music
            },
            Self::MusicLowDelay => Settings {
                frame_size: 240,
                application: Application::RestrictedLowDelay,
                ..music
            },
            Self::Surround => Settings {
                channels: 6,
                bitrate: 256_000,
                ..music
            },
            Self::Ambisonics => Settings {
                channels: 4,
                bitrate: 192_000,
                ..music
            },
        }
    }

    /// Returns what a codec gets besides the samples or packets.
    fn input(self) -> Digest {
        let settings = self.settings();
        let numbers = [
            i32::from(settings.sample_rate),
            settings.channels as i32,
            settings.frame_size as i32,
            settings.bitrate,
            i32::from(settings.application),
            i32::from(settings.rate_control == RateControl::Cbr),
            i32::from(settings.fec == InbandFec::Enabled),
        ];
        let mut input = Digest::new();
        input.add(numbers.into_iter().flat_map(i32::to_le_bytes));
        input
    }

    fn is_voice(self) -> bool {
        self.settings().application == Application::Voip
    }

    /// Reads the clip and mixes it to the channels of the signal.
    fn read(self, vectors: &Path) -> Result<Vec<i16>, Error> {
        let vector = if self.is_voice() {
            "testvector06.dec"
        } else {
            "testvector01.dec"
        };
        let path = vectors.join(vector);
        let source = read_clip(&path).map_err(|source| Error::Clip { path, source })?;
        let clip = source.iter().skip(2 * MIX_DELAY);
        let mono = clip.clone().map(|[l, r]| l.midpoint(*r));
        let pcm = match self {
            Self::Voice12k | Self::Voice32k | Self::Voice10ms | Self::VoiceFec => mono.collect(),
            Self::Voice16khz => {
                let mono: Vec<i16> = mono.collect();
                let mut resampler = ResamplerState::default();
                resampler.init(48000, 16000, ResamplerUser::Encoder)?;
                let mut pcm = vec![0; mono.len() / 3];
                resampler.resample(&mut pcm, &mono, select_arch());
                pcm
            }
            Self::Music64k | Self::Music128k | Self::MusicCbr | Self::MusicLowDelay => {
                clip.flatten().copied().collect()
            }
            Self::Surround => mix(&source, |m| {
                [m.left, 0.7 * m.mid, m.right, m.side[0], m.side[1], m.low]
            }),
            Self::Ambisonics => mix(&source, |m| {
                [
                    m.mid,
                    0.5 * (m.left - m.right),
                    0.5 * (m.back[0] + m.back[1]),
                    0.5 * (m.side[0] + m.side[1]),
                ]
            }),
        };
        Ok(pcm)
    }
}

/// The settings of the codec for a signal.
struct Settings {
    sample_rate: SampleRate,
    channels: usize,
    /// Samples per channel.
    frame_size: usize,
    bitrate: i32,
    application: Application,
    rate_control: RateControl,
    fec: InbandFec,
    /// The mode of most packets.
    mode: Mode,
}

#[derive(Debug, Error)]
enum Error {
    #[error("reading {path}")]
    Clip { path: PathBuf, source: io::Error },
    #[error("the operation needs a voice or music signal")]
    MultistreamSignal,
    #[error(transparent)]
    Opurs(#[from] opurs_shipped::Error),
    #[error("libopus returned {0}")]
    Libopus(c_int),
    #[error(transparent)]
    Library(#[from] libloading::Error),
    #[error("a frame decodes to {0} samples per channel")]
    SampleCount(usize),
    #[error("the clip has {0} frames")]
    FrameCount(usize),
    #[error("most packets do not use the mode {0:?}")]
    Mode(Mode),
    #[error("most packets have no FEC data")]
    NoFec,
    #[error("the FEC data does not change the output")]
    UnusedFec,
    #[error("an input is neither a packet, a loss nor FEC data")]
    UnknownInput,
    #[error(transparent)]
    Resampler(#[from] SilkError),
    #[error(transparent)]
    Counter(#[from] CounterError),
}

/// Reads the clip and the samples that [`mix`] needs before it.
fn read_clip(path: &Path) -> io::Result<Vec<[i16; 2]>> {
    let mut file = File::open(path)?;
    let history = 2 * MIX_DELAY;
    file.seek(SeekFrom::Start(4 * (CLIP_START - history) as u64))?;
    let mut bytes = vec![0; 4 * (history + CLIP_LEN)];
    file.read_exact(&mut bytes)?;
    let (samples, _) = bytes.as_chunks();
    let clip = samples
        .iter()
        .map(|&[a, b, c, d]| [i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])])
        .collect();
    Ok(clip)
}

/// A single stereo sample with the signals the other channels are mixed from.
struct Mix {
    left: f32,
    right: f32,
    mid: f32,
    /// The input 12 ms earlier at -6 dB.
    side: [f32; 2],
    /// The input 24 ms earlier at -9 dB.
    back: [f32; 2],
    /// The mid signal below 120 Hz.
    low: f32,
}

/// Mixes `N` channels, for all samples of `clip` except the first `2 * MIX_DELAY`.
fn mix<const N: usize>(clip: &[[i16; 2]], channels: impl Fn(Mix) -> [f32; N]) -> Vec<i16> {
    let smoothing = 1.0 - f32::exp(-TAU * 120.0 / SAMPLE_RATE as f32);
    let (mut once, mut twice) = (0.0, 0.0);
    let delayed = clip.iter().skip(MIX_DELAY).zip(clip);
    clip.iter()
        .skip(2 * MIX_DELAY)
        .zip(delayed)
        .flat_map(|(now, (side, back))| {
            let [left, right] = now.map(f32::from);
            let mid = 0.5 * (left + right);
            once += smoothing * (mid - once);
            twice += smoothing * (once - twice);
            channels(Mix {
                left,
                right,
                mid,
                side: side.map(|x| 0.5 * f32::from(x)),
                back: back.map(|x| 0.35 * f32::from(x)),
                low: twice,
            })
        })
        .map(|x| x.round() as i16)
        .collect()
}

/// Encodes a frame and returns the length of its packet.
type Encode = Box<dyn FnMut(&[i16], &mut [u8]) -> Result<usize, Error>>;
/// Decodes a packet or replaces a lost one, and returns the samples per channel.
type Decode = Box<dyn FnMut(Input<'_>, &mut [i16]) -> Result<usize, Error>>;

/// The streams of a signal, as its decoder needs them.
enum Format {
    Single(Channels),
    Multistream(Layout),
    Projection(Layout, DemixingMatrix),
}

fn opurs_encoder(run: &Run, complexity: u8) -> Result<(Encode, Format), Error> {
    let settings = run.signal.settings();
    let bitrate = Bitrate::try_from(settings.bitrate)?;
    let complexity = Complexity::try_from(complexity)?;
    let application = settings.application;
    let channels = match run.signal {
        Signal::Surround => {
            let family = MappingFamily::Vorbis;
            let mut encoder =
                multistream::Encoder::surround(SampleRate::Hz48000, 6, family, application)?;
            encoder.set_bitrate(bitrate);
            encoder.set_complexity(complexity);
            let format = Format::Multistream(encoder.layout().clone());
            let encode = move |pcm: &[i16], packet: &mut [u8]| Ok(encoder.encode(pcm, packet)?);
            return Ok((Box::new(encode), format));
        }
        Signal::Ambisonics => {
            let family = MappingFamily::AmbisonicsProjection;
            let mut encoder =
                projection::Encoder::new(SampleRate::Hz48000, 4, family, application)?;
            encoder.set_bitrate(bitrate);
            encoder.set_complexity(complexity);
            let format = Format::Projection(encoder.layout().clone(), encoder.demixing_matrix());
            let encode = move |pcm: &[i16], packet: &mut [u8]| Ok(encoder.encode(pcm, packet)?);
            return Ok((Box::new(encode), format));
        }
        _ if settings.channels == 1 => Channels::Mono,
        _ => Channels::Stereo,
    };
    let mut encoder = Encoder::new(settings.sample_rate, channels, application)?;
    encoder.set_bitrate(bitrate);
    encoder.set_complexity(complexity);
    encoder.set_rate_control(settings.rate_control);
    if settings.fec == InbandFec::Enabled {
        encoder.set_inband_fec(settings.fec);
        encoder.set_packet_loss(PacketLoss::try_from(LOST_PERCENT)?);
    }
    #[cfg(feature = "dred")]
    if run.operation == Operation::EncodeDred {
        encoder.set_packet_loss(PacketLoss::try_from(10)?);
        encoder.set_dred_duration(opurs_shipped::DredDuration::try_from(48)?);
    }
    let encode = move |pcm: &[i16], packet: &mut [u8]| Ok(encoder.encode(pcm, packet)?);
    Ok((Box::new(encode), Format::Single(channels)))
}

fn opurs_decoder(run: &Run, format: &Format) -> Result<Decode, Error> {
    let complexity = Complexity::try_from(run.complexity)?;
    let decode: Decode = match format {
        Format::Single(channels) => {
            let mut decoder = Decoder::new(run.signal.settings().sample_rate, *channels)?;
            decoder.set_complexity(complexity);
            #[cfg(feature = "osce")]
            if run.operation == Operation::DecodeBwe {
                decoder.set_osce_bwe(opurs_shipped::OsceBwe::Enabled);
            }
            Box::new(move |input, pcm| Ok(decoder.decode(input, pcm)?))
        }
        Format::Multistream(layout) => {
            let mut decoder = multistream::Decoder::new(SampleRate::Hz48000, layout)?;
            decoder.set_complexity(complexity);
            Box::new(move |input, pcm| Ok(decoder.decode(input, pcm)?))
        }
        Format::Projection(layout, matrix) => {
            let mut decoder = projection::Decoder::new(SampleRate::Hz48000, layout, matrix)?;
            decoder.set_complexity(complexity);
            Box::new(move |input, pcm| Ok(decoder.decode(input, pcm)?))
        }
    };
    Ok(decode)
}

type EncodeFn<S> = unsafe extern "C" fn(*mut S, *const i16, c_int, *mut u8, i32) -> c_int;
type DecodeFn<S> = unsafe extern "C" fn(*mut S, *const u8, i32, *mut i16, c_int, c_int) -> c_int;
type ControlFn<S> = unsafe extern "C" fn(*mut S, c_int, ...) -> c_int;

/// The libopus this program is built with, or one loaded from a shared library.
#[derive(Clone, Copy)]
struct Libopus(Option<&'static Library>);

/// Returns a pointer to a function of libopus.
macro_rules! function {
    ($libopus:expr, $function:ident: $type:ty) => {{
        let linked: $type = $function;
        match $libopus.0 {
            None => linked,
            // SAFETY: the library is a libopus, and the assignment to `linked` checks that libopus
            // declares the function with this type.
            Some(library) => *unsafe { library.get::<$type>(stringify!($function)) }?,
        }
    }};
}

impl Libopus {
    /// Loads libopus from `path`, and never unloads it.
    fn load(path: &Path) -> Result<Self, Error> {
        // SAFETY: the user passes a build of libopus, whose initializers have no preconditions.
        let library = unsafe { Library::new(path) }?;
        Ok(Self(Some(Box::leak(Box::new(library)))))
    }

    fn version(self) -> Result<String, Error> {
        let version =
            function!(self, opus_get_version_string: unsafe extern "C" fn() -> *const c_char);
        // SAFETY: the function takes nothing and returns a static string that ends with a null.
        let version = unsafe { CStr::from_ptr(version()) };
        Ok(version.to_string_lossy().into_owned())
    }

    fn encoder(self, run: &Run) -> Result<Encode, Error> {
        let settings = run.signal.settings();
        let sample_rate = i32::from(settings.sample_rate);
        let channels = settings.channels as c_int;
        let application = c_int::from(settings.application);
        let mut error = 0;
        match run.signal {
            Signal::Surround => {
                let create = function!(self, opus_multistream_surround_encoder_create:
                    unsafe extern "C" fn(
                        i32, c_int, c_int, *mut c_int, *mut c_int, *mut u8, c_int, *mut c_int,
                    ) -> *mut OpusMSEncoder);
                let control =
                    function!(self, opus_multistream_encoder_ctl: ControlFn<OpusMSEncoder>);
                let encode = function!(self, opus_multistream_encode: EncodeFn<OpusMSEncoder>);
                let (mut streams, mut coupled_streams, mut mapping) = (0, 0, [0; 6]);
                // SAFETY: every pointer is to a writable local, and `mapping` has an entry for
                // each of the 6 channels.
                let state = unsafe {
                    create(
                        sample_rate,
                        channels,
                        1,
                        &raw mut streams,
                        &raw mut coupled_streams,
                        mapping.as_mut_ptr(),
                        application,
                        &raw mut error,
                    )
                };
                check(error)?;
                // SAFETY: `state` is a new encoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_encoder(state, control, encode, run) }
            }
            Signal::Ambisonics => {
                let create = function!(self, opus_projection_ambisonics_encoder_create:
                    unsafe extern "C" fn(
                        i32, c_int, c_int, *mut c_int, *mut c_int, c_int, *mut c_int,
                    ) -> *mut c_void);
                let control = function!(self, opus_projection_encoder_ctl: ControlFn<c_void>);
                let encode = function!(self, opus_projection_encode: EncodeFn<c_void>);
                let (mut streams, mut coupled_streams) = (0, 0);
                // SAFETY: every pointer is to a writable local.
                let state = unsafe {
                    create(
                        sample_rate,
                        channels,
                        3,
                        &raw mut streams,
                        &raw mut coupled_streams,
                        application,
                        &raw mut error,
                    )
                };
                check(error)?;
                // SAFETY: `state` is a new encoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_encoder(state, control, encode, run) }
            }
            _ => {
                let create = function!(self, opus_encoder_create:
                    unsafe extern "C" fn(i32, c_int, c_int, *mut c_int) -> *mut OpusEncoder);
                let control = function!(self, opus_encoder_ctl: ControlFn<OpusEncoder>);
                let encode = function!(self, opus_encode: EncodeFn<OpusEncoder>);
                // SAFETY: `error` is writable.
                let state = unsafe { create(sample_rate, channels, application, &raw mut error) };
                check(error)?;
                // SAFETY: `state` is a new encoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_encoder(state, control, encode, run) }
            }
        }
    }

    fn decoder(self, run: &Run, format: &Format) -> Result<Decode, Error> {
        let settings = run.signal.settings();
        let sample_rate = i32::from(settings.sample_rate);
        let channels = settings.channels as c_int;
        let mut error = 0;
        match format {
            Format::Single(_) => {
                let create = function!(self, opus_decoder_create:
                    unsafe extern "C" fn(i32, c_int, *mut c_int) -> *mut OpusDecoder);
                let control = function!(self, opus_decoder_ctl: ControlFn<OpusDecoder>);
                let decode = function!(self, opus_decode: DecodeFn<OpusDecoder>);
                // SAFETY: `error` is writable.
                let state = unsafe { create(sample_rate, channels, &raw mut error) };
                check(error)?;
                // SAFETY: `state` is a new decoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_decoder(state, control, decode, run) }
            }
            Format::Multistream(layout) => {
                let create = function!(self, opus_multistream_decoder_create:
                    unsafe extern "C" fn(
                        i32, c_int, c_int, c_int, *const u8, *mut c_int,
                    ) -> *mut OpusMSDecoder);
                let control =
                    function!(self, opus_multistream_decoder_ctl: ControlFn<OpusMSDecoder>);
                let decode = function!(self, opus_multistream_decode: DecodeFn<OpusMSDecoder>);
                // SAFETY: the mapping of a layout has an entry for each channel, libopus only
                // reads it, and `error` is writable.
                let state = unsafe {
                    create(
                        sample_rate,
                        channels,
                        c_int::from(layout.streams()),
                        c_int::from(layout.coupled_streams()),
                        layout.mapping().as_ptr(),
                        &raw mut error,
                    )
                };
                check(error)?;
                // SAFETY: `state` is a new decoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_decoder(state, control, decode, run) }
            }
            Format::Projection(layout, matrix) => {
                let create = function!(self, opus_projection_decoder_create:
                    unsafe extern "C" fn(
                        i32, c_int, c_int, c_int, *mut u8, i32, *mut c_int,
                    ) -> *mut c_void);
                let control = function!(self, opus_projection_decoder_ctl: ControlFn<c_void>);
                let decode = function!(self, opus_projection_decode: DecodeFn<c_void>);
                let matrix = matrix.as_bytes();
                // SAFETY: libopus only reads the matrix, in spite of the `*mut`, and at most the
                // length passed with it. `error` is writable.
                let state = unsafe {
                    create(
                        sample_rate,
                        channels,
                        c_int::from(layout.streams()),
                        c_int::from(layout.coupled_streams()),
                        matrix.as_ptr().cast_mut(),
                        matrix.len() as i32,
                        &raw mut error,
                    )
                };
                check(error)?;
                // SAFETY: `state` is a new decoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_decoder(state, control, decode, run) }
            }
        }
    }
}

/// Applies the settings of `run` to an encoder of libopus, and never frees it.
///
/// # Safety
///
/// `state` is a live encoder for the channels of the signal, nothing else uses it, and `control`
/// and `encode` are the functions of its type.
unsafe fn start_encoder<S: 'static>(
    state: *mut S,
    control: ControlFn<S>,
    encode: EncodeFn<S>,
    run: &Run,
) -> Result<Encode, Error> {
    // SAFETY: the caller passes a live encoder with its functions, and every request here takes
    // one int.
    let set = |request, value: i32| check(unsafe { control(state, request, value) });
    let settings = run.signal.settings();
    set(c::OPUS_SET_BITRATE_REQUEST, settings.bitrate)?;
    set(c::OPUS_SET_COMPLEXITY_REQUEST, i32::from(run.complexity))?;
    if settings.rate_control == RateControl::Cbr {
        set(c::OPUS_SET_VBR_REQUEST, 0)?;
    }
    if settings.fec == InbandFec::Enabled {
        set(c::OPUS_SET_INBAND_FEC_REQUEST, 1)?;
        set(c::OPUS_SET_PACKET_LOSS_PERC_REQUEST, LOST_PERCENT.into())?;
    }
    #[cfg(feature = "dred")]
    if run.operation == Operation::EncodeDred {
        set(c::OPUS_SET_PACKET_LOSS_PERC_REQUEST, 10)?;
        set(c::OPUS_SET_DRED_DURATION_REQUEST, 48)?;
    }
    let channels = settings.channels;
    Ok(Box::new(move |pcm, packet| {
        let frame_size = (pcm.len() / channels) as c_int;
        // SAFETY: the caller gave this closure the only use of a live encoder. `pcm` holds
        // `frame_size` samples for each channel, and `packet` is writable for its length.
        let len = unsafe {
            encode(
                state,
                pcm.as_ptr(),
                frame_size,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        };
        Ok(check(len)? as usize)
    }))
}

/// Applies the settings of `run` to a decoder of libopus, and never frees it.
///
/// # Safety
///
/// `state` is a live decoder for the channels of the signal, nothing else uses it, and `control`
/// and `decode` are the functions of its type.
unsafe fn start_decoder<S: 'static>(
    state: *mut S,
    control: ControlFn<S>,
    decode: DecodeFn<S>,
    run: &Run,
) -> Result<Decode, Error> {
    // SAFETY: the caller passes a live decoder with its functions, and every request here takes
    // one int.
    let set = |request, value: i32| check(unsafe { control(state, request, value) });
    set(c::OPUS_SET_COMPLEXITY_REQUEST, i32::from(run.complexity))?;
    #[cfg(feature = "osce")]
    if run.operation == Operation::DecodeBwe {
        set(c::OPUS_SET_OSCE_BWE_REQUEST, 1)?;
    }
    let channels = run.signal.settings().channels;
    Ok(Box::new(move |input, pcm| {
        let (packet, fec) = match input {
            Input::Packet(packet) => (Some(packet), 0),
            Input::Fec(packet) => (Some(packet), 1),
            Input::Lost => (None, 0),
            _ => return Err(Error::UnknownInput),
        };
        let (data, len) = packet.map_or((ptr::null(), 0), |p| (p.as_ptr(), p.len() as i32));
        let frame_size = (pcm.len() / channels) as c_int;
        // SAFETY: the caller gave this closure the only use of a live decoder. `data` is null with
        // length 0 or a whole packet, and `pcm` has room for `frame_size` samples for each channel.
        let samples = unsafe { decode(state, data, len, pcm.as_mut_ptr(), frame_size, fec) };
        Ok(check(samples)? as usize)
    }))
}

fn check(result: c_int) -> Result<c_int, Error> {
    if result < 0 {
        return Err(Error::Libopus(result));
    }
    Ok(result)
}

fn main() -> ExitCode {
    match run(Cli::parse().implementation) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprint!("error: {error}");
            for cause in iter::successors(error.source(), |&cause| cause.source()) {
                eprint!(": {cause}");
            }
            eprintln!();
            ExitCode::FAILURE
        }
    }
}

fn run(implementation: Implementation) -> Result<(), Error> {
    let (run, libopus) = match implementation {
        Implementation::Opurs(run) => (run, None),
        Implementation::Libopus { library, run } => {
            let libopus = library.map_or(Ok(Libopus(None)), |path| Libopus::load(&path))?;
            println!("version {}", libopus.version()?);
            (run, Some(libopus))
        }
    };
    if run.operation.is_single_stream() && run.signal.settings().channels > 2 {
        return Err(Error::MultistreamSignal);
    }
    let pcm = run.signal.read(&run.vectors)?;
    let coding = match run.operation {
        Operation::Encode => encode_passes(&run, libopus, &pcm)?,
        #[cfg(feature = "dred")]
        Operation::EncodeDred => encode_passes(&run, libopus, &pcm)?,
        _ => decode_passes(&run, libopus, &pcm)?,
    };
    check_frames(&run.signal.settings(), coding.frames)?;
    println!("frames {}", coding.frames);
    println!("input {:016x}", coding.input.0);
    println!("output {:016x}", coding.output.0);
    if let Some(Cost { time, count }) = coding.cost {
        println!("nanoseconds {}", time.as_nanos());
        println!("cycles {}", count.cycles);
        println!("instructions {}", count.instructions);
    }
    Ok(())
}

/// Checks that the frames have the length of the clip.
fn check_frames(settings: &Settings, frames: usize) -> Result<(), Error> {
    if frames * settings.frame_size != CLIP_SECONDS * settings.sample_rate as usize {
        return Err(Error::FrameCount(frames));
    }
    Ok(())
}

/// The coded clip.
struct Coding {
    frames: usize,
    /// The settings with the samples of an encoder or the packets of a decoder.
    input: Digest,
    /// The packets of an encoder or the samples of a decoder.
    output: Digest,
    /// The cost of all passes, or `None` without any.
    cost: Option<Cost>,
}

/// An FNV-1a hash.
#[derive(PartialEq)]
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }

    fn add_packet(&mut self, packet: &[u8]) {
        self.add((packet.len() as u64).to_le_bytes());
        self.add(packet.iter().copied());
    }

    fn add_samples(&mut self, samples: &[i16]) {
        self.add(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    }
}

/// Encodes the clip once for its output, and `passes` times for the cost.
fn encode_passes(run: &Run, libopus: Option<Libopus>, pcm: &[i16]) -> Result<Coding, Error> {
    let mut encode = match libopus {
        Some(libopus) => libopus.encoder(run)?,
        None => opurs_encoder(run, run.complexity)?.0,
    };
    let packets = encode_clip(run, &mut encode, pcm)?;
    let mut input = run.signal.input();
    input.add_samples(pcm);
    let mut output = Digest::new();
    for packet in &packets {
        output.add_packet(packet);
    }
    let settings = run.signal.settings();
    let mut packet = vec![0; MAX_PACKET];
    let cost = measure(run.passes, || {
        for frame in pcm.chunks_exact(settings.frame_size * settings.channels) {
            encode(frame, &mut packet)?;
        }
        Ok(())
    })?;
    Ok(Coding {
        frames: packets.len(),
        input,
        output,
        cost,
    })
}

/// Encodes the clip, and checks that the packets are what the signal stands for.
///
/// # Errors
///
/// If most packets have another mode, or if they need FEC data and most have none.
fn encode_clip(run: &Run, encode: &mut Encode, pcm: &[i16]) -> Result<Vec<Vec<u8>>, Error> {
    let settings = run.signal.settings();
    let mut packet = vec![0; MAX_PACKET];
    let packets = pcm
        .chunks_exact(settings.frame_size * settings.channels)
        .map(|frame| {
            let len = encode(frame, &mut packet)?;
            Ok(packet.iter().copied().take(len).collect())
        })
        .collect::<Result<Vec<Vec<u8>>, Error>>()?;
    let is_most = |count: usize| 2 * count > packets.len();
    // The first byte gives the mode, also for the first stream of a multistream packet. Without
    // its two low bits it is a packet with an empty frame.
    let modes = packets.iter().filter_map(|packet| {
        let toc = packet.first()? & !3;
        Packet::parse(&[toc]).ok().map(|packet| packet.mode())
    });
    if !is_most(modes.filter(|mode| *mode == settings.mode).count()) {
        return Err(Error::Mode(settings.mode));
    }
    let has_lbrr = |packet: &&Vec<u8>| Packet::parse(packet).is_ok_and(|p| p.has_lbrr());
    if settings.fec == InbandFec::Enabled && !is_most(packets.iter().filter(has_lbrr).count()) {
        return Err(Error::NoFec);
    }
    Ok(packets)
}

/// Decodes the packets of the clip once for the output, and `passes` times for the cost.
fn decode_passes(run: &Run, libopus: Option<Libopus>, pcm: &[i16]) -> Result<Coding, Error> {
    let (mut encode, format) = opurs_encoder(run, 10)?;
    let packets = encode_clip(run, &mut encode, pcm)?;
    let decoder = || match libopus {
        Some(libopus) => libopus.decoder(run, &format),
        None => opurs_decoder(run, &format),
    };
    let settings = run.signal.settings();
    let inputs = list_inputs(run, &packets, settings.fec);
    let mut decode = decoder()?;
    let output = decode_clip(&settings, &mut decode, &inputs)?;
    let concealed = list_inputs(run, &packets, InbandFec::Disabled);
    if inputs != concealed {
        check_fec(&settings, &output, &mut decoder()?, &concealed)?;
    }
    let mut input = run.signal.input();
    for frame in &inputs {
        let (kind, packet) = match *frame {
            Input::Lost => (0, [].as_slice()),
            Input::Packet(packet) => (1, packet),
            Input::Fec(packet) => (2, packet),
            _ => return Err(Error::UnknownInput),
        };
        input.add([kind]);
        input.add_packet(packet);
    }
    let mut pcm = vec![0; settings.frame_size * settings.channels];
    let cost = measure(run.passes, || {
        inputs
            .iter()
            .try_for_each(|input| decode_frame(&settings, &mut decode, *input, &mut pcm))
    })?;
    Ok(Coding {
        frames: inputs.len(),
        input,
        output,
        cost,
    })
}

/// Checks that the output changes if a new decoder conceals the losses.
fn check_fec(
    settings: &Settings,
    output: &Digest,
    decode: &mut Decode,
    concealed: &[Input<'_>],
) -> Result<(), Error> {
    if *output == decode_clip(settings, decode, concealed)? {
        return Err(Error::UnusedFec);
    }
    Ok(())
}

/// Returns what the decoder gets for each frame.
fn list_inputs<'a>(run: &Run, packets: &'a [Vec<u8>], fec: InbandFec) -> Vec<Input<'a>> {
    let next = packets.iter().skip(1).map(Some).chain([None]);
    let frames = packets.iter().zip(next).enumerate();
    let inputs = frames.map(|(i, (packet, next))| {
        let is_lost = run.operation == Operation::DecodeLossy && i % 5 == 4;
        match next {
            _ if !is_lost => Input::Packet(packet),
            Some(next) if fec == InbandFec::Enabled => Input::Fec(next),
            _ => Input::Lost,
        }
    });
    inputs.collect()
}

fn decode_clip(
    settings: &Settings,
    decode: &mut Decode,
    inputs: &[Input<'_>],
) -> Result<Digest, Error> {
    let mut pcm = vec![0; settings.frame_size * settings.channels];
    let mut output = Digest::new();
    for input in inputs {
        decode_frame(settings, decode, *input, &mut pcm)?;
        output.add_samples(&pcm);
    }
    Ok(output)
}

/// Decodes a frame.
///
/// # Errors
///
/// If the decoder fails or returns another number of samples than a frame has.
fn decode_frame(
    settings: &Settings,
    decode: &mut Decode,
    input: Input<'_>,
    pcm: &mut [i16],
) -> Result<(), Error> {
    let samples = decode(input, pcm)?;
    if samples != settings.frame_size {
        return Err(Error::SampleCount(samples));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_as(signal: Signal, packet: &'static [u8]) -> Result<Vec<Vec<u8>>, Error> {
        let run = Run {
            operation: Operation::Encode,
            signal,
            complexity: 5,
            passes: 0,
            vectors: PathBuf::new(),
        };
        let mut encode: Encode = Box::new(|_, buffer| {
            buffer[..packet.len()].copy_from_slice(packet);
            Ok(packet.len())
        });
        encode_clip(&run, &mut encode, &[0; 10 * 960])
    }

    #[test]
    fn encode_clip_rejects_another_mode() {
        let [silk, hybrid, celt] = [&[0x48, 0], &[0x78, 0], &[0xf8, 0]];
        encode_as(Signal::Voice12k, silk).unwrap();
        encode_as(Signal::Voice32k, hybrid).unwrap();
        for (signal, packet) in [
            (Signal::Voice12k, hybrid),
            (Signal::Voice32k, celt),
            (Signal::Voice32k, silk),
        ] {
            let result = encode_as(signal, packet);
            assert!(matches!(result, Err(Error::Mode(_))));
        }
    }

    #[test]
    fn encode_clip_rejects_packets_without_fec() {
        encode_as(Signal::VoiceFec, &[0x78, 0x40]).unwrap();
        let result = encode_as(Signal::VoiceFec, &[0x78, 0x80]);
        assert!(matches!(result, Err(Error::NoFec)));
    }

    /// Returns a decoder with the first byte of a packet as each sample, and 0 for losses.
    fn setup_decoder(samples: usize) -> Decode {
        Box::new(move |input, pcm| {
            pcm.fill(match input {
                Input::Packet(packet) | Input::Fec(packet) => packet[0].into(),
                Input::Lost => 0,
                _ => panic!("the clips have no {input:?}"),
            });
            Ok(samples)
        })
    }

    #[test]
    fn check_fec_rejects_unused_data() {
        let settings = Signal::VoiceFec.settings();
        let concealed = [Input::Packet(&[1]), Input::Lost];
        let check = |fec: &'static [u8]| {
            let inputs = [Input::Packet(&[1]), Input::Fec(fec)];
            let output = decode_clip(&settings, &mut setup_decoder(960), &inputs)?;
            check_fec(&settings, &output, &mut setup_decoder(960), &concealed)
        };
        check(&[1]).unwrap();
        let result = check(&[0]);
        assert!(matches!(result, Err(Error::UnusedFec)));
    }

    #[test]
    fn decode_clip_rejects_a_frame_of_another_length() {
        let settings = Signal::Voice32k.settings();
        let decode = |samples| decode_clip(&settings, &mut setup_decoder(samples), &[Input::Lost]);
        assert!(decode(960).is_ok());
        for samples in [0, 480, 1920] {
            let result = decode(samples);
            assert!(matches!(result, Err(Error::SampleCount(_))));
        }
    }

    #[test]
    fn check_frames_rejects_a_part_of_the_clip() {
        check_frames(&Signal::Voice16khz.settings(), 250).unwrap();
        check_frames(&Signal::MusicLowDelay.settings(), 1000).unwrap();
        for frames in [0, 249, 251] {
            let result = check_frames(&Signal::Voice32k.settings(), frames);
            assert!(matches!(result, Err(Error::FrameCount(_))));
        }
    }
}
