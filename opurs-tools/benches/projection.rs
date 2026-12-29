//! End-to-end projection benchmarks: Rust vs C reference.
//!
//! The time covers coding the whole clip, without creating the codec. Both decoders get the packets,
//! the layout and the demixing matrix of opurs.
//!
//! Run with: `cargo bench -p opurs-tools --bench projection`

#![allow(unsafe_code, reason = "calls the C reference library")]

#[path = "common/coding.rs"]
mod coding;

use core::f32::consts::PI;
use std::{cell::LazyCell, ffi::c_void};

use coding::{check_control, check_count, encode_packets, time_decode, time_encode};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    opus_projection_ambisonics_encoder_create as c_opus_projection_ambisonics_encoder_create,
    opus_projection_decode as c_opus_projection_decode,
    opus_projection_decoder_create as c_opus_projection_decoder_create,
    opus_projection_decoder_destroy as c_opus_projection_decoder_destroy,
    opus_projection_encode as c_opus_projection_encode,
    opus_projection_encoder_ctl as c_opus_projection_encoder_ctl,
    opus_projection_encoder_destroy as c_opus_projection_encoder_destroy,
};
use opurs::{
    Application, Bitrate, Complexity, Input, SampleRate,
    internals::MappingMatrix,
    multistream::{Layout, MappingFamily},
    projection::{self, DemixingMatrix},
};

const SAMPLE_RATE: i32 = 48_000;
const MAPPING_FAMILY_AMBISONICS: i32 = 3;
const MAX_PACKET: usize = 4000;
const FRAMES_PER_ITER: usize = 50;

const CHANNELS: [i32; 2] = [4, 9];
const FRAME_SIZES: [(usize, &str); 2] = [(480, "10ms"), (960, "20ms")];
const BITRATES: [i32; 2] = [96_000, 192_000];
const COMPLEXITIES: [u8; 2] = [2, 10];

struct PreparedProjection {
    channels: i32,
    streams: i32,
    coupled_streams: i32,
    demixing_matrix: Vec<u8>,
    packets: Vec<Vec<u8>>,
}

fn gen_pcm(channels: i32, frame_size: usize, frames: usize) -> Vec<i16> {
    let channels = channels as usize;
    let samples = frame_size * frames;
    let mut pcm = Vec::with_capacity(samples * channels);
    for i in 0..samples {
        let t = i as f32 / SAMPLE_RATE as f32;
        for ch in 0..channels {
            let freq = 220.0 + 70.0 * ch as f32;
            let amp = 16000.0 - 600.0 * ch as f32;
            let sample = (f32::sin(2.0 * PI * freq * t) * amp) as i16;
            pcm.push(sample);
        }
    }
    pcm
}

fn create_rust_encoder(
    channels: i32,
    bitrate: i32,
    complexity: u8,
) -> (projection::Encoder, i32, i32) {
    let mut enc = projection::Encoder::new(
        SampleRate::Hz48000,
        u8::try_from(channels).unwrap(),
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("rust projection encoder create");
    enc.set_bitrate(Bitrate::try_from(bitrate).unwrap());
    enc.set_complexity(Complexity::try_from(complexity).unwrap());
    let streams = i32::from(enc.layout().streams());
    let coupled_streams = i32::from(enc.layout().coupled_streams());
    (enc, streams, coupled_streams)
}

fn create_c_encoder(channels: i32, bitrate: i32, complexity: u8) -> *mut c_void {
    let mut streams = -1i32;
    let mut coupled_streams = -1i32;
    let mut err = 0i32;
    // SAFETY: C validates the channel count and the mapping family, and the pointers are to live
    // locals it writes.
    let enc = unsafe {
        c_opus_projection_ambisonics_encoder_create(
            SAMPLE_RATE,
            channels,
            MAPPING_FAMILY_AMBISONICS,
            &raw mut streams,
            &raw mut coupled_streams,
            OPUS_APPLICATION_AUDIO,
            &raw mut err,
        )
    };
    assert!(!enc.is_null(), "c projection encoder create failed: {err}");
    for (request, value) in [
        (OPUS_SET_BITRATE_REQUEST, bitrate),
        (OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity)),
    ] {
        // SAFETY: `enc` is a live C projection encoder, and both requests read exactly one
        // `opus_int32`.
        check_control(unsafe { c_opus_projection_encoder_ctl(enc, request, value) });
    }
    enc
}

fn create_rust_decoder(prepared: &PreparedProjection) -> projection::Decoder {
    let mapping: Vec<u8> = (0..u8::try_from(prepared.channels).unwrap()).collect();
    let layout = Layout::new(
        u8::try_from(prepared.streams).unwrap(),
        u8::try_from(prepared.coupled_streams).unwrap(),
        &mapping,
    )
    .expect("rust projection layout");
    let matrix = DemixingMatrix::new(&prepared.demixing_matrix, 0);
    projection::Decoder::new(SampleRate::Hz48000, &layout, &matrix)
        .expect("rust projection decoder create")
}

fn create_c_decoder(prepared: &PreparedProjection) -> *mut c_void {
    let mut err = 0i32;
    // SAFETY: C only reads `prepared.demixing_matrix`, for the `prepared.demixing_matrix.len()`
    // bytes given here, and writes its status into the live local `err`.
    let dec = unsafe {
        c_opus_projection_decoder_create(
            SAMPLE_RATE,
            prepared.channels,
            prepared.streams,
            prepared.coupled_streams,
            prepared.demixing_matrix.as_ptr() as *mut u8,
            prepared.demixing_matrix.len() as i32,
            &raw mut err,
        )
    };
    assert!(!dec.is_null(), "c projection decoder create failed: {err}");
    dec
}

fn pre_encode(channels: i32, frame_size: usize, bitrate: i32, pcm: &[i16]) -> PreparedProjection {
    let (mut enc, streams, coupled_streams) = create_rust_encoder(channels, bitrate, 10);
    let demixing_matrix = enc.demixing_matrix().as_bytes().to_vec();

    let frame_len = frame_size * channels as usize;
    let packets = encode_packets(pcm, frame_len, MAX_PACKET, |frame, packet| {
        enc.encode(frame, packet).unwrap()
    });
    PreparedProjection {
        channels,
        streams,
        coupled_streams,
        demixing_matrix,
        packets,
    }
}

fn bench_projection_encode_cmp(c: &mut Criterion) {
    let mut group = c.benchmark_group("projection_encode_cmp");
    group.sample_size(10);

    for channels in CHANNELS {
        for (frame_size, frame_label) in FRAME_SIZES {
            let frame_len = frame_size * channels as usize;
            let pcm = LazyCell::new(|| gen_pcm(channels, frame_size, FRAMES_PER_ITER));
            for (bitrate, complexity) in BITRATES
                .into_iter()
                .flat_map(|bitrate| COMPLEXITIES.map(|complexity| (bitrate, complexity)))
            {
                let id = format!("{channels}ch_{frame_label}_{bitrate}_c{complexity}");

                group.bench_function(BenchmarkId::new("rust", &id), |b| {
                    let (mut enc, _, _) = create_rust_encoder(channels, bitrate, complexity);
                    time_encode(b, &pcm, frame_len, MAX_PACKET, |frame, packet| {
                        enc.encode(frame, packet).unwrap()
                    });
                });

                group.bench_function(BenchmarkId::new("c", &id), |b| {
                    let enc = create_c_encoder(channels, bitrate, complexity);
                    time_encode(b, &pcm, frame_len, MAX_PACKET, |frame, packet| {
                        // SAFETY: `enc` is a live C projection encoder, `frame` holds the
                        // `frame_size` samples per channel C reads, and `packet` is writable for
                        // its whole length.
                        check_count(unsafe {
                            c_opus_projection_encode(
                                enc,
                                frame.as_ptr(),
                                frame_size as i32,
                                packet.as_mut_ptr(),
                                packet.len() as i32,
                            )
                        })
                    });
                    // SAFETY: `enc` is a live C projection encoder and is not used again.
                    unsafe { c_opus_projection_encoder_destroy(enc) };
                });
            }
        }
    }

    group.finish();
}

fn bench_projection_decode_cmp(c: &mut Criterion) {
    let mut group = c.benchmark_group("projection_decode_cmp");
    group.sample_size(10);

    for channels in CHANNELS {
        for (frame_size, frame_label) in FRAME_SIZES {
            for bitrate in BITRATES {
                let prepared = LazyCell::new(|| {
                    let pcm = gen_pcm(channels, frame_size, FRAMES_PER_ITER);
                    pre_encode(channels, frame_size, bitrate, &pcm)
                });
                let id = format!("{channels}ch_{frame_label}_{bitrate}");
                let channels = channels as usize;

                group.bench_function(BenchmarkId::new("rust", &id), |b| {
                    let mut dec = create_rust_decoder(&prepared);
                    time_decode(b, &prepared.packets, channels, frame_size, |packet, pcm| {
                        dec.decode(Input::Packet(packet), pcm).unwrap()
                    });
                });

                group.bench_function(BenchmarkId::new("c", &id), |b| {
                    let dec = create_c_decoder(&prepared);
                    time_decode(b, &prepared.packets, channels, frame_size, |packet, pcm| {
                        // SAFETY: `dec` is a live C projection decoder, `packet` is readable for
                        // its whole length, and `pcm` has room for `frame_size` samples per
                        // channel.
                        check_count(unsafe {
                            c_opus_projection_decode(
                                dec,
                                packet.as_ptr(),
                                packet.len() as i32,
                                pcm.as_mut_ptr(),
                                frame_size as i32,
                                0,
                            )
                        })
                    });
                    // SAFETY: `dec` is a live C projection decoder and is not used again.
                    unsafe { c_opus_projection_decoder_destroy(dec) };
                });
            }
        }
    }

    group.finish();
}

fn bench_projection_matrix_apply(c: &mut Criterion) {
    let mut group = c.benchmark_group("projection_matrix_apply");
    group.sample_size(10);

    for channels in [4i32, 9, 16] {
        for (frame_size, frame_label) in FRAME_SIZES {
            let (enc, streams, coupled_streams) = create_rust_encoder(channels, BITRATES[0], 10);
            let input_channels = (streams + coupled_streams) as usize;
            let demixing_matrix = enc.demixing_matrix().as_bytes().to_vec();
            let matrix = MappingMatrix::from_bytes_le(
                channels as usize,
                input_channels,
                0,
                &demixing_matrix,
            )
            .expect("mapping matrix from bytes");
            let input: Vec<f32> = gen_pcm(streams + coupled_streams, frame_size, 1)
                .into_iter()
                .map(|sample| f32::from(sample) / 32768.0)
                .collect();
            let id = format!("{channels}ch_{frame_label}");

            group.bench_function(BenchmarkId::from_parameter(id), |b| {
                b.iter(|| {
                    let mut output = vec![0i16; frame_size * channels as usize];
                    for input_row in 0..input_channels {
                        matrix
                            .multiply_channel_out_short(
                                &input[input_row..],
                                input_row,
                                input_channels,
                                &mut output,
                                channels as usize,
                                frame_size,
                            )
                            .expect("matrix apply");
                    }
                    black_box(output);
                });
            });
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_projection_encode_cmp,
    bench_projection_decode_cmp,
    bench_projection_matrix_apply
);
criterion_main!(benches);
