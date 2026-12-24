//! Matrix functions mixing the channels of the projection codec.

use std::{ffi::c_void, fmt::Debug};

use criterion::Criterion;
use libopus_sys as c;
use opurs::{
    Application, Error, SampleRate, internals::MappingMatrix, multistream::MappingFamily,
    projection,
};

use crate::{
    compare::compare,
    signal::{FRAME_SIZE, FRAMES, Signal},
};

/// First-order and second-order ambisonics.
const CHANNELS: [usize; 2] = [4, 9];
/// The streams interleave the samples of this many channels.
const STREAM_CHANNELS: usize = 2;

type ChannelIn<T> =
    fn(&MappingMatrix, &[T], usize, &mut [f32], usize, usize, usize) -> Result<(), Error>;
type ChannelInC<T> = unsafe extern "C" fn(*const c_void, *const T, i32, *mut f32, i32, i32, i32);
type ChannelOut<T> =
    fn(&MappingMatrix, &[f32], usize, usize, &mut [T], usize, usize) -> Result<(), Error>;
type ChannelOutC<T> = unsafe extern "C" fn(*const c_void, *const f32, i32, i32, *mut T, i32, i32);

/// The demixing matrix of the projection encoder, in Rust and in C.
struct Matrices {
    rust: MappingMatrix,
    c: *const c_void,
}

impl Matrices {
    fn new(channels: usize) -> Self {
        let encoder = projection::Encoder::new(
            SampleRate::Hz48000,
            channels as u8,
            MappingFamily::AmbisonicsProjection,
            Application::Audio,
        )
        .unwrap();
        let matrix = encoder.demixing_matrix();
        let rust = MappingMatrix::from_bytes_le(channels, channels, 0, matrix.as_bytes()).unwrap();
        let n = channels as i32;
        // SAFETY: `data` holds the `n * n` coefficients C copies.
        let c = unsafe { c::opurs_hot_mapping_matrix_create(n, n, rust.data().as_ptr()) };
        Self { rust, c }
    }
}

/// Returns 20 ms frames of `channels` interleaved channels, each a delayed copy of the music.
fn read_frames<T>(channels: usize, convert: fn(i16) -> T) -> Vec<Vec<T>> {
    let signal = Signal::read_music();
    (0..FRAMES)
        .map(|frame| {
            signal.pcm[frame * FRAME_SIZE * signal.channels..]
                .windows(channels)
                .step_by(signal.channels)
                .take(FRAME_SIZE)
                .flatten()
                .map(|&x| convert(x))
                .collect()
        })
        .collect()
}

/// Times mixing the input channels into every stream, as the encoder does for each frame.
fn compare_channel_in<T>(
    criterion: &mut Criterion,
    name: &str,
    convert: fn(i16) -> T,
    rust: ChannelIn<T>,
    c: ChannelInC<T>,
) {
    for channels in CHANNELS {
        let matrices = Matrices::new(channels);
        let stream_len = STREAM_CHANNELS * FRAME_SIZE;
        compare(
            criterion,
            name,
            &format!("{channels}ch"),
            &read_frames(channels, convert),
            vec![0.0; channels.div_ceil(STREAM_CHANNELS) * stream_len],
            |input, out| {
                for row in 0..channels {
                    let start = row / STREAM_CHANNELS * stream_len + row % STREAM_CHANNELS;
                    rust(
                        &matrices.rust,
                        input,
                        channels,
                        &mut out[start..],
                        row,
                        STREAM_CHANNELS,
                        FRAME_SIZE,
                    )
                    .unwrap();
                }
            },
            |input, out| {
                for row in 0..channels {
                    let start = row / STREAM_CHANNELS * stream_len + row % STREAM_CHANNELS;
                    // SAFETY: `input` holds `FRAME_SIZE` samples of each channel, and `out` has
                    // room for `FRAME_SIZE` samples of both channels of the stream from `start`.
                    // The matrix is never freed, and has `channels` rows and columns.
                    unsafe {
                        c(
                            matrices.c,
                            input.as_ptr(),
                            channels as i32,
                            out[start..].as_mut_ptr(),
                            row as i32,
                            STREAM_CHANNELS as i32,
                            FRAME_SIZE as i32,
                        );
                    }
                }
            },
        );
    }
}

/// Times mixing every stream into the output channels, as the decoder does for each frame.
fn compare_channel_out<T: Clone + Default + Debug>(
    criterion: &mut Criterion,
    name: &str,
    rust: ChannelOut<T>,
    c: ChannelOutC<T>,
) {
    for channels in CHANNELS {
        let matrices = Matrices::new(channels);
        let stream_len = STREAM_CHANNELS * FRAME_SIZE;
        let streams = channels.div_ceil(STREAM_CHANNELS);
        // The decoder's samples are not whole numbers of 16-bit steps.
        let inputs = read_frames(STREAM_CHANNELS * streams, |x| {
            0.793 * f32::from(x) / 32768.0
        });
        compare(
            criterion,
            name,
            &format!("{channels}ch"),
            &inputs,
            vec![T::default(); channels * FRAME_SIZE],
            |input, out| {
                out.fill(T::default());
                for row in 0..channels {
                    let start = row / STREAM_CHANNELS * stream_len + row % STREAM_CHANNELS;
                    rust(
                        &matrices.rust,
                        &input[start..],
                        row,
                        STREAM_CHANNELS,
                        out,
                        channels,
                        FRAME_SIZE,
                    )
                    .unwrap();
                }
            },
            |input, out| {
                out.fill(T::default());
                for row in 0..channels {
                    let start = row / STREAM_CHANNELS * stream_len + row % STREAM_CHANNELS;
                    // SAFETY: `input` holds `FRAME_SIZE` samples of both channels of the stream
                    // from `start`, and `out` holds `FRAME_SIZE` samples of each channel. The
                    // matrix is never freed, and has `channels` rows and columns.
                    unsafe {
                        c(
                            matrices.c,
                            input[start..].as_ptr(),
                            row as i32,
                            STREAM_CHANNELS as i32,
                            out.as_mut_ptr(),
                            channels as i32,
                            FRAME_SIZE as i32,
                        );
                    }
                }
            },
        );
    }
}

pub(crate) fn bench_multiply_channel_in(criterion: &mut Criterion) {
    compare_channel_in(
        criterion,
        "multiply_channel_in_float",
        |x| f32::from(x) / 32768.0,
        MappingMatrix::multiply_channel_in_float,
        c::mapping_matrix_multiply_channel_in_float,
    );
    compare_channel_in(
        criterion,
        "multiply_channel_in_short",
        |x| x,
        MappingMatrix::multiply_channel_in_short,
        c::mapping_matrix_multiply_channel_in_short,
    );
    compare_channel_in(
        criterion,
        "multiply_channel_in_int24",
        |x| 256 * i32::from(x),
        MappingMatrix::multiply_channel_in_int24,
        c::mapping_matrix_multiply_channel_in_int24,
    );
}

pub(crate) fn bench_multiply_channel_out(criterion: &mut Criterion) {
    compare_channel_out(
        criterion,
        "multiply_channel_out_float",
        MappingMatrix::multiply_channel_out_float,
        c::mapping_matrix_multiply_channel_out_float,
    );
    compare_channel_out(
        criterion,
        "multiply_channel_out_short",
        MappingMatrix::multiply_channel_out_short,
        c::mapping_matrix_multiply_channel_out_short,
    );
    compare_channel_out(
        criterion,
        "multiply_channel_out_int24",
        MappingMatrix::multiply_channel_out_int24,
        c::mapping_matrix_multiply_channel_out_int24,
    );
}
