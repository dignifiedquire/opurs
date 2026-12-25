//! Codes a test clip with opurs or libopus, for a profiler that counts the cycles of the process.

#![allow(unsafe_code, reason = "calls the C reference library")]
#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{
    error::Error as _,
    f32::consts::TAU,
    ffi::{CStr, c_char, c_int, c_void},
    fs::File,
    hint::black_box,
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
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, Input, SampleRate,
    multistream::{self, Layout, MappingFamily},
    projection::{self, DemixingMatrix},
};
use thiserror::Error;

const SAMPLE_RATE: i32 = 48000;
const FRAME_SIZE: usize = 960;
const MAX_PACKET: usize = 4000;
const CLIP_START: u64 = 5 * SAMPLE_RATE as u64;
const CLIP_LEN: usize = 5 * SAMPLE_RATE as usize;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

#[derive(Parser)]
#[command(about = "Codes 5 seconds of audio with opurs or libopus, to count the CPU cycles")]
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
    /// Times the clip is coded. With 0 the program only prepares.
    #[arg(long, default_value_t = 20)]
    passes: u32,
    /// Bytes allocated before the codec, to move its state on the heap.
    #[arg(long, default_value_t = 0)]
    heap_offset: usize,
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
    /// Decodes with every fifth packet lost.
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
    /// Stereo music at 64 kbps.
    Music64k,
    /// Stereo music at 128 kbps.
    Music128k,
    /// 5.1 music at 256 kbps.
    Surround,
    /// First-order ambisonics at 192 kbps with the projection API.
    Ambisonics,
}

impl Signal {
    fn channels(self) -> usize {
        match self {
            Self::Voice12k | Self::Voice32k => 1,
            Self::Music64k | Self::Music128k => 2,
            Self::Surround => 6,
            Self::Ambisonics => 4,
        }
    }

    fn bitrate(self) -> i32 {
        match self {
            Self::Voice12k => 12_000,
            Self::Voice32k => 32_000,
            Self::Music64k => 64_000,
            Self::Music128k => 128_000,
            Self::Surround => 256_000,
            Self::Ambisonics => 192_000,
        }
    }

    fn application(self) -> Application {
        match self {
            Self::Voice12k | Self::Voice32k => Application::Voip,
            _ => Application::Audio,
        }
    }

    /// Reads the clip and mixes it to the channels of the signal.
    fn read(self, vectors: &Path) -> Result<Vec<i16>, Error> {
        let vector = match self {
            Self::Voice12k | Self::Voice32k => "testvector06.dec",
            _ => "testvector01.dec",
        };
        let path = vectors.join(vector);
        let clip = read_clip(&path).map_err(|source| Error::Clip { path, source })?;
        let pcm = match self {
            Self::Voice12k | Self::Voice32k => clip.iter().map(|[l, r]| l.midpoint(*r)).collect(),
            Self::Music64k | Self::Music128k => clip.into_flattened(),
            Self::Surround => mix(&clip, |m| {
                [m.left, 0.7 * m.mid, m.right, m.side[0], m.side[1], m.low]
            }),
            Self::Ambisonics => mix(&clip, |m| {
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

#[derive(Debug, Error)]
enum Error {
    #[error("reading {path}")]
    Clip { path: PathBuf, source: io::Error },
    #[error("the operation needs a voice or music signal")]
    MultistreamSignal,
    #[error(transparent)]
    Opurs(#[from] opurs::Error),
    #[error("libopus returned {0}")]
    Libopus(c_int),
    #[error(transparent)]
    Library(#[from] libloading::Error),
}

fn read_clip(path: &Path) -> io::Result<Vec<[i16; 2]>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(4 * CLIP_START))?;
    let mut bytes = vec![0; 4 * CLIP_LEN];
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

fn mix<const N: usize>(clip: &[[i16; 2]], channels: impl Fn(Mix) -> [f32; N]) -> Vec<i16> {
    const DELAY: usize = 576;
    let smoothing = 1.0 - f32::exp(-TAU * 120.0 / SAMPLE_RATE as f32);
    let (mut once, mut twice) = (0.0, 0.0);
    let delayed = clip.iter().skip(DELAY).zip(clip);
    clip.iter()
        .skip(2 * DELAY)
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
/// Decodes a packet or conceals a lost one.
type Decode = Box<dyn FnMut(Option<&[u8]>, &mut [i16]) -> Result<(), Error>>;

/// The streams of a signal, as its decoder needs them.
enum Format {
    Single(Channels),
    Multistream(Layout),
    Projection(Layout, DemixingMatrix),
}

fn opurs_encoder(run: &Run, complexity: u8) -> Result<(Encode, Format), Error> {
    let bitrate = Bitrate::try_from(run.signal.bitrate())?;
    let complexity = Complexity::try_from(complexity)?;
    let application = run.signal.application();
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
        Signal::Voice12k | Signal::Voice32k => Channels::Mono,
        Signal::Music64k | Signal::Music128k => Channels::Stereo,
    };
    let mut encoder = Encoder::new(SampleRate::Hz48000, channels, application)?;
    encoder.set_bitrate(bitrate);
    encoder.set_complexity(complexity);
    #[cfg(feature = "dred")]
    if run.operation == Operation::EncodeDred {
        encoder.set_packet_loss(opurs::PacketLoss::try_from(10)?);
        encoder.set_dred_duration(opurs::DredDuration::try_from(48)?);
    }
    let encode = move |pcm: &[i16], packet: &mut [u8]| Ok(encoder.encode(pcm, packet)?);
    Ok((Box::new(encode), Format::Single(channels)))
}

fn opurs_decoder(run: &Run, format: &Format) -> Result<Decode, Error> {
    let complexity = Complexity::try_from(run.complexity)?;
    let decode: Decode = match format {
        Format::Single(channels) => {
            let mut decoder = Decoder::new(SampleRate::Hz48000, *channels)?;
            decoder.set_complexity(complexity);
            #[cfg(feature = "osce")]
            if run.operation == Operation::DecodeBwe {
                decoder.set_osce_bwe(opurs::OsceBwe::Enabled);
            }
            Box::new(move |packet, pcm| Ok(decoder.decode(as_input(packet), pcm).map(drop)?))
        }
        Format::Multistream(layout) => {
            let mut decoder = multistream::Decoder::new(SampleRate::Hz48000, layout)?;
            decoder.set_complexity(complexity);
            Box::new(move |packet, pcm| Ok(decoder.decode(as_input(packet), pcm).map(drop)?))
        }
        Format::Projection(layout, matrix) => {
            let mut decoder = projection::Decoder::new(SampleRate::Hz48000, layout, matrix)?;
            decoder.set_complexity(complexity);
            Box::new(move |packet, pcm| Ok(decoder.decode(as_input(packet), pcm).map(drop)?))
        }
    };
    Ok(decode)
}

fn as_input(packet: Option<&[u8]>) -> Input<'_> {
    packet.map_or(Input::Lost, Input::Packet)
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
        let channels = run.signal.channels() as c_int;
        let application = c_int::from(run.signal.application());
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
                        SAMPLE_RATE,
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
                        SAMPLE_RATE,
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
                let state = unsafe { create(SAMPLE_RATE, channels, application, &raw mut error) };
                check(error)?;
                // SAFETY: `state` is a new encoder for `channels` channels, nothing else has a
                // pointer to it, and both functions are those of its type.
                unsafe { start_encoder(state, control, encode, run) }
            }
        }
    }

    fn decoder(self, run: &Run, format: &Format) -> Result<Decode, Error> {
        let channels = run.signal.channels() as c_int;
        let mut error = 0;
        match format {
            Format::Single(_) => {
                let create = function!(self, opus_decoder_create:
                    unsafe extern "C" fn(i32, c_int, *mut c_int) -> *mut OpusDecoder);
                let control = function!(self, opus_decoder_ctl: ControlFn<OpusDecoder>);
                let decode = function!(self, opus_decode: DecodeFn<OpusDecoder>);
                // SAFETY: `error` is writable.
                let state = unsafe { create(SAMPLE_RATE, channels, &raw mut error) };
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
                        SAMPLE_RATE,
                        channels,
                        layout.streams() as c_int,
                        layout.coupled_streams() as c_int,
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
                        SAMPLE_RATE,
                        channels,
                        layout.streams() as c_int,
                        layout.coupled_streams() as c_int,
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
    set(c::OPUS_SET_BITRATE_REQUEST, run.signal.bitrate())?;
    set(c::OPUS_SET_COMPLEXITY_REQUEST, i32::from(run.complexity))?;
    #[cfg(feature = "dred")]
    if run.operation == Operation::EncodeDred {
        set(c::OPUS_SET_PACKET_LOSS_PERC_REQUEST, 10)?;
        set(c::OPUS_SET_DRED_DURATION_REQUEST, 48)?;
    }
    let channels = run.signal.channels();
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
    let channels = run.signal.channels();
    Ok(Box::new(move |packet, pcm| {
        let (data, len) = packet.map_or((ptr::null(), 0), |p| (p.as_ptr(), p.len() as i32));
        let frame_size = (pcm.len() / channels) as c_int;
        // SAFETY: the caller gave this closure the only use of a live decoder. `data` is null with
        // length 0 or a whole packet, and `pcm` has room for `frame_size` samples for each channel.
        let samples = unsafe { decode(state, data, len, pcm.as_mut_ptr(), frame_size, 0) };
        check(samples).map(drop)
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

unsafe extern "C" {
    fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    fn read(file: c_int, buffer: *mut c_void, count: usize) -> isize;
}

/// Counts the cycles and instructions of this thread in user mode.
struct Counters([c_int; 2]);

impl Counters {
    fn open() -> Self {
        Self([0u64, 1].map(|event| {
            // A `perf_event_attr` of the first version: the size, the event and the bits that
            // leave out the kernel and the hypervisor.
            let attr: [u64; 8] = [64 << 32, event, 0, 0, 0, 0b110_0000, 0, 0];
            // SAFETY: 364 is `perf_event_open` on 32-bit ARM, which only reads `attr`.
            let file = unsafe { syscall(364, attr.as_ptr(), 0, -1, -1, 0) };
            assert!(file >= 0, "{}", io::Error::last_os_error());
            file as c_int
        }))
    }

    fn read(&self) -> [u64; 2] {
        self.0.map(|file| {
            let mut count = 0u64;
            // SAFETY: `count` has room for the 8 bytes.
            let len = unsafe { read(file, (&raw mut count).cast(), 8) };
            assert_eq!(len, 8);
            count
        })
    }
}

/// Prints the lowest and the median cycles and instructions of a pass.
fn print_counts(counts: &[[u64; 2]]) {
    for (i, name) in ["cycles", "instructions"].iter().enumerate() {
        let mut counts: Vec<u64> = counts.windows(2).map(|w| w[1][i] - w[0][i]).collect();
        counts.sort_unstable();
        if let Some(min) = counts.first() {
            println!("{name} {min} {}", counts[counts.len() / 2]);
        }
    }
}

fn run(implementation: Implementation) -> Result<(), Error> {
    let (run, libopus) = match implementation {
        Implementation::Opurs(run) => (run, None),
        Implementation::Libopus { library, run } => {
            let libopus = library.map_or(Ok(Libopus(None)), |path| Libopus::load(&path))?;
            println!("{}", libopus.version()?);
            (run, Some(libopus))
        }
    };
    if run.operation.is_single_stream() && run.signal.channels() > 2 {
        return Err(Error::MultistreamSignal);
    }
    let pcm = run.signal.read(&run.vectors)?;
    black_box(vec![0u8; run.heap_offset].leak());
    let hash = match run.operation {
        Operation::Encode => encode_passes(&run, libopus, &pcm)?,
        #[cfg(feature = "dred")]
        Operation::EncodeDred => encode_passes(&run, libopus, &pcm)?,
        _ => decode_passes(&run, libopus, &pcm)?,
    };
    println!("output {hash:016x}");
    Ok(())
}

/// Encodes the clip `passes` times, and returns a hash of the packets.
fn encode_passes(run: &Run, libopus: Option<Libopus>, pcm: &[i16]) -> Result<u64, Error> {
    let mut encode = match libopus {
        Some(libopus) => libopus.encoder(run)?,
        None => opurs_encoder(run, run.complexity)?.0,
    };
    let mut packet = vec![0; MAX_PACKET];
    let mut hash = FNV_OFFSET;
    let counters = Counters::open();
    let mut counts = vec![counters.read()];
    for _ in 0..run.passes {
        for frame in pcm.chunks_exact(FRAME_SIZE * run.signal.channels()) {
            let len = encode(frame, &mut packet)?;
            hash = add_to_hash(hash, packet.iter().take(len));
        }
        counts.push(counters.read());
    }
    print_counts(&counts);
    Ok(hash)
}

/// Decodes the packets of the clip `passes` times, and returns a hash of every 37th sample.
fn decode_passes(run: &Run, libopus: Option<Libopus>, pcm: &[i16]) -> Result<u64, Error> {
    let (mut encode, format) = opurs_encoder(run, 10)?;
    let mut packet = vec![0; MAX_PACKET];
    let frame_len = FRAME_SIZE * run.signal.channels();
    let packets = pcm
        .chunks_exact(frame_len)
        .map(|frame| {
            let len = encode(frame, &mut packet)?;
            Ok(packet.iter().copied().take(len).collect())
        })
        .collect::<Result<Vec<Vec<u8>>, Error>>()?;
    let mut decode = match libopus {
        Some(libopus) => libopus.decoder(run, &format)?,
        None => opurs_decoder(run, &format)?,
    };
    let mut decoded = vec![0; frame_len];
    let mut hash = FNV_OFFSET;
    let counters = Counters::open();
    let mut counts = vec![counters.read()];
    for _ in 0..run.passes {
        for (i, packet) in packets.iter().enumerate() {
            let lost = run.operation == Operation::DecodeLossy && i % 5 == 4;
            decode((!lost).then_some(packet), &mut decoded)?;
            for sample in decoded.iter().step_by(37) {
                hash = add_to_hash(hash, &sample.to_le_bytes());
            }
        }
        counts.push(counters.read());
    }
    print_counts(&counts);
    Ok(hash)
}

/// Continues an FNV-1a hash.
fn add_to_hash<'a>(hash: u64, bytes: impl IntoIterator<Item = &'a u8>) -> u64 {
    bytes.into_iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
