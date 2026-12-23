//! End-to-end projection benchmarks: Rust vs C reference.
//!
//! Run with: `cargo bench -p opurs-tools --bench projection`

#![allow(unsafe_code, reason = "calls the C reference library")]

use core::f32::consts::PI;
use std::ffi::c_void;

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use libopus_sys::{
    OPUS_APPLICATION_AUDIO, OPUS_OK, OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
    OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST, OPUS_SET_BITRATE_REQUEST,
    OPUS_SET_COMPLEXITY_REQUEST,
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

#[derive(Clone)]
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
    let streams = enc.layout().streams() as i32;
    let coupled_streams = enc.layout().coupled_streams() as i32;
    (enc, streams, coupled_streams)
}

fn create_c_encoder(channels: i32, bitrate: i32, complexity: u8) -> (*mut c_void, i32, i32) {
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
    let set_bitrate =
        // SAFETY: `enc` is a live C projection encoder, and this request reads exactly one
        // `opus_int32`.
        unsafe { c_opus_projection_encoder_ctl(enc, OPUS_SET_BITRATE_REQUEST, bitrate) };
    assert_eq!(set_bitrate, OPUS_OK, "c projection set bitrate failed");
    let set_complexity =
        // SAFETY: `enc` is a live C projection encoder, and this request reads exactly one
        // `opus_int32`.
        unsafe { c_opus_projection_encoder_ctl(enc, OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity)) };
    assert_eq!(
        set_complexity, OPUS_OK,
        "c projection set complexity failed"
    );
    (enc, streams, coupled_streams)
}

fn fetch_c_demixing_matrix(enc: *mut c_void) -> Vec<u8> {
    let mut matrix_size = 0i32;
    // SAFETY: `enc` is a live C projection encoder, and this request writes exactly one
    // `opus_int32` into the live local `matrix_size`.
    let ret = unsafe {
        c_opus_projection_encoder_ctl(
            enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE_REQUEST,
            &raw mut matrix_size,
        )
    };
    assert_eq!(ret, OPUS_OK, "c projection matrix size ctl failed");
    assert!(matrix_size > 0, "invalid c projection matrix size");

    let mut matrix = vec![0u8; matrix_size as usize];
    // SAFETY: `enc` is a live C projection encoder, and this request writes the matrix only if
    // `matrix_size`, the length of `matrix`, is its exact size.
    let ret = unsafe {
        c_opus_projection_encoder_ctl(
            enc,
            OPUS_PROJECTION_GET_DEMIXING_MATRIX_REQUEST,
            matrix.as_mut_ptr(),
            matrix_size,
        )
    };
    assert_eq!(ret, OPUS_OK, "c projection matrix ctl failed");
    matrix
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

fn pre_encode_rust(
    channels: i32,
    frame_size: usize,
    bitrate: i32,
    pcm: &[i16],
) -> PreparedProjection {
    let (mut enc, streams, coupled_streams) = create_rust_encoder(channels, bitrate, 10);
    let demixing_matrix = enc.demixing_matrix().as_bytes().to_vec();

    let mut packets = Vec::new();
    for frame in pcm.chunks_exact(frame_size * channels as usize) {
        let mut packet = vec![0u8; MAX_PACKET];
        let len = enc
            .encode(frame, &mut packet)
            .expect("rust projection encode failed");
        assert!(len > 0, "rust projection encode returned zero");
        packet.truncate(len);
        packets.push(packet);
    }
    PreparedProjection {
        channels,
        streams,
        coupled_streams,
        demixing_matrix,
        packets,
    }
}

fn pre_encode_c(channels: i32, frame_size: usize, bitrate: i32, pcm: &[i16]) -> PreparedProjection {
    let (enc, streams, coupled_streams) = create_c_encoder(channels, bitrate, 10);
    let demixing_matrix = fetch_c_demixing_matrix(enc);

    let mut packets = Vec::new();
    for frame in pcm.chunks_exact(frame_size * channels as usize) {
        let mut packet = vec![0u8; MAX_PACKET];
        // SAFETY: `enc` is a live C projection encoder, `frame` holds the `frame_size` samples per
        // channel C reads, and `packet` is writable for its whole length.
        let len = unsafe {
            c_opus_projection_encode(
                enc,
                frame.as_ptr(),
                frame_size as i32,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        };
        assert!(len > 0, "c projection encode failed: {len}");
        packet.truncate(len as usize);
        packets.push(packet);
    }
    // SAFETY: `enc` is a live C projection encoder and is not used again.
    unsafe { c_opus_projection_encoder_destroy(enc) };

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
            let pcm = gen_pcm(channels, frame_size, FRAMES_PER_ITER);
            for (bitrate, complexity) in BITRATES
                .into_iter()
                .flat_map(|bitrate| COMPLEXITIES.map(|complexity| (bitrate, complexity)))
            {
                let id = format!("{channels}ch_{frame_label}_{bitrate}_c{complexity}");

                group.bench_function(BenchmarkId::new("rust", &id), |b| {
                    b.iter(|| {
                        let (mut enc, _, _) = create_rust_encoder(channels, bitrate, complexity);
                        let mut packet = vec![0u8; MAX_PACKET];
                        let mut total = 0usize;
                        for frame in pcm.chunks_exact(frame_size * channels as usize) {
                            let len = enc.encode(frame, &mut packet).unwrap();
                            total += len;
                        }
                        black_box(total);
                    });
                });

                group.bench_function(BenchmarkId::new("c", &id), |b| {
                    b.iter(|| {
                        let (enc, _, _) = create_c_encoder(channels, bitrate, complexity);
                        let mut packet = vec![0u8; MAX_PACKET];
                        let mut total = 0i32;
                        for frame in pcm.chunks_exact(frame_size * channels as usize) {
                            // SAFETY: `enc` is a live C projection encoder, `frame` holds the
                            // `frame_size` samples per channel C reads, and `packet` is writable
                            // for its whole length.
                            total += unsafe {
                                c_opus_projection_encode(
                                    enc,
                                    frame.as_ptr(),
                                    frame_size as i32,
                                    packet.as_mut_ptr(),
                                    packet.len() as i32,
                                )
                            };
                        }
                        // SAFETY: `enc` is a live C projection encoder and is not used again.
                        unsafe { c_opus_projection_encoder_destroy(enc) };
                        black_box(total);
                    });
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
                let pcm = gen_pcm(channels, frame_size, FRAMES_PER_ITER);
                let prepared_rust = pre_encode_rust(channels, frame_size, bitrate, &pcm);
                let prepared_c = pre_encode_c(channels, frame_size, bitrate, &pcm);
                let id = format!("{channels}ch_{frame_label}_{bitrate}");

                group.bench_function(BenchmarkId::new("rust", &id), |b| {
                    b.iter(|| {
                        let mut dec = create_rust_decoder(&prepared_rust);
                        let mut out = vec![0i16; frame_size * channels as usize];
                        let mut total = 0usize;
                        for packet in &prepared_rust.packets {
                            total += dec.decode(Input::Packet(packet), &mut out).unwrap();
                        }
                        black_box(total);
                    });
                });

                group.bench_function(BenchmarkId::new("c", &id), |b| {
                    b.iter(|| {
                        let dec = create_c_decoder(&prepared_c);
                        let mut out = vec![0i16; frame_size * channels as usize];
                        let mut total = 0i32;
                        for packet in &prepared_c.packets {
                            // SAFETY: `dec` is a live C projection decoder, `packet` is readable
                            // for its whole length, and `out` has room for `frame_size` samples per
                            // channel.
                            total += unsafe {
                                c_opus_projection_decode(
                                    dec,
                                    packet.as_ptr(),
                                    packet.len() as i32,
                                    out.as_mut_ptr(),
                                    frame_size as i32,
                                    0,
                                )
                            };
                        }
                        // SAFETY: `dec` is a live C projection decoder and is not used again.
                        unsafe { c_opus_projection_decoder_destroy(dec) };
                        black_box(total);
                    });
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
                channels,
                streams + coupled_streams,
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
