//! Passes over a whole clip. The first failed call stops the benchmark.
//!
//! A timed iteration is one pass. The codec and the buffers are created before the first iteration,
//! and the codec keeps its state from one iteration to the next.

use std::{ffi::c_int, slice::ChunksExact};

use criterion::{Bencher, black_box};
use libopus_sys::OPUS_OK;

/// Times the encoding of `pcm` in frames of `frame_len` samples.
pub(crate) fn time_encode(
    b: &mut Bencher<'_>,
    pcm: &[i16],
    frame_len: usize,
    max_packet: usize,
    mut encode: impl FnMut(&[i16], &mut [u8]) -> usize,
) {
    let frames = split_frames(pcm, frame_len);
    let mut packet = vec![0; max_packet];
    b.iter(|| {
        for frame in frames.clone() {
            check_packet_len(encode(frame, &mut packet), max_packet);
            black_box(&packet);
        }
    });
}

/// Times the decoding of `inputs` to frames of `frame_size` samples per channel.
pub(crate) fn time_decode<T>(
    b: &mut Bencher<'_>,
    inputs: &[T],
    channels: usize,
    frame_size: usize,
    mut decode: impl FnMut(&T, &mut [i16]) -> usize,
) {
    assert!(!inputs.is_empty(), "the clip has no packets");
    let mut pcm = vec![0; frame_size * channels];
    b.iter(|| {
        for input in inputs {
            assert_eq!(decode(input, &mut pcm), frame_size, "samples per channel");
            black_box(&pcm);
        }
    });
}

/// Encodes `pcm` in frames of `frame_len` samples.
pub(crate) fn encode_packets(
    pcm: &[i16],
    frame_len: usize,
    max_packet: usize,
    mut encode: impl FnMut(&[i16], &mut [u8]) -> usize,
) -> Vec<Vec<u8>> {
    split_frames(pcm, frame_len)
        .map(|frame| {
            let mut packet = vec![0; max_packet];
            let len = encode(frame, &mut packet);
            check_packet_len(len, max_packet);
            packet.truncate(len);
            packet
        })
        .collect()
}

/// Returns the length or the sample count from a call of libopus.
pub(crate) fn check_count(result: c_int) -> usize {
    assert!(result >= 0, "libopus returned the error {result}");
    result as usize
}

/// Checks the status of a control request to libopus.
pub(crate) fn check_control(status: c_int) {
    assert_eq!(status, OPUS_OK, "libopus rejected a control request");
}

fn split_frames(pcm: &[i16], frame_len: usize) -> ChunksExact<'_, i16> {
    let frames = pcm.chunks_exact(frame_len);
    assert!(
        frames.len() > 0 && frames.remainder().is_empty(),
        "{} samples are not whole frames of {frame_len}",
        pcm.len()
    );
    frames
}

fn check_packet_len(len: usize, max_packet: usize) {
    assert!(
        (1..=max_packet).contains(&len),
        "a packet of {len} bytes in a buffer of {max_packet}"
    );
}
