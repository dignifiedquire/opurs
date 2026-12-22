//! End-to-end codec comparison: Rust vs C reference (libopus-sys with SIMD).
//!
//! When compiled with default features (simd enabled), the C reference uses
//! RTCD (Runtime CPU Dispatch) for SIMD acceleration (AVX2/SSE on x86, NEON on aarch64).
//!
//! Run with: `cargo bench -p opurs-tools --bench codec_comparison`

#![allow(unsafe_code, reason = "calls the C reference library")]

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use libopus_sys::{
    OpusDecoder as COpusDecoder, OpusEncoder as COpusEncoder, opus_decode as c_opus_decode,
    opus_decoder_create as c_opus_decoder_create, opus_decoder_destroy as c_opus_decoder_destroy,
    opus_encode as c_opus_encode, opus_encoder_create as c_opus_encoder_create,
    opus_encoder_ctl as c_opus_encoder_ctl, opus_encoder_destroy as c_opus_encoder_destroy,
};
use opurs::{Complexity, Input};

const SAMPLE_RATE: i32 = 48000;
const FRAME_SIZE_20MS: usize = 960; // 48000 * 20 / 1000

const OPUS_APPLICATION_AUDIO: i32 = 2049;
const OPUS_APPLICATION_VOIP: i32 = 2048;
const OPUS_SET_BITRATE_REQUEST: i32 = 4002;
const OPUS_SET_COMPLEXITY_REQUEST: i32 = 4010;

/// Generate deterministic 16-bit PCM audio.
fn generate_pcm(num_frames: usize, channels: usize) -> Vec<i16> {
    let total_samples = num_frames * FRAME_SIZE_20MS * channels;
    let mut pcm = Vec::with_capacity(total_samples);
    let mut phase1: f64 = 0.0;
    let mut phase2: f64 = 0.0;
    let freq1 = 440.0 / SAMPLE_RATE as f64;
    let freq2 = 1000.0 / SAMPLE_RATE as f64;
    for i in 0..num_frames * FRAME_SIZE_20MS {
        let sample = ((phase1 * std::f64::consts::TAU).sin() * 16000.0
            + (phase2 * std::f64::consts::TAU).sin() * 8000.0) as i16;
        for _ch in 0..channels {
            pcm.push(sample);
        }
        phase1 += freq1;
        phase2 += freq2;
        if i % 4800 == 0 {
            phase1 += 0.001;
        }
    }
    pcm
}

/// Pre-encode audio using Rust encoder to produce packets for decode benchmarks.
fn pre_encode_rust(pcm: &[i16], channels: i32, bitrate: i32) -> Vec<Vec<u8>> {
    let mut encoder = opurs::Encoder::new(
        opurs::SampleRate::Hz48000,
        opurs::Channels::try_from(channels).unwrap(),
        opurs::Application::Audio,
    )
    .unwrap();
    encoder.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
    encoder.set_complexity(Complexity::try_from(10).unwrap());

    let frame_samples = FRAME_SIZE_20MS * channels as usize;
    let mut packets = Vec::new();
    let mut output = vec![0u8; 1500];

    for frame in pcm.chunks_exact(frame_samples) {
        let len = encoder.encode(frame, &mut output).expect("encode failed");
        assert!(len > 0, "encode returned zero");
        packets.push(output[..len].to_vec());
    }
    packets
}

fn bench_encode_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("opus_encode_cmp");
    group.sample_size(20);

    let channels = 2i32;
    let num_frames = 50; // 1 second of audio
    let pcm = generate_pcm(num_frames, channels as usize);
    let frame_samples = FRAME_SIZE_20MS * channels as usize;

    for &bitrate in &[64000, 128000] {
        let label = format!("{}kbps_stereo", bitrate / 1000);

        // Rust encoder (with SIMD dispatch)
        group.bench_with_input(BenchmarkId::new("rust", &label), &bitrate, |b, &bitrate| {
            let mut encoder = opurs::Encoder::new(
                opurs::SampleRate::Hz48000,
                opurs::Channels::try_from(channels).unwrap(),
                opurs::Application::Audio,
            )
            .unwrap();
            encoder.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
            encoder.set_complexity(Complexity::try_from(10).unwrap());
            let mut output = vec![0u8; 1500];

            b.iter(|| {
                let mut total_bytes = 0usize;
                for frame in pcm.chunks_exact(frame_samples) {
                    total_bytes += encoder.encode(frame, &mut output).unwrap();
                }
                black_box(total_bytes)
            })
        });

        // C encoder (with SIMD via RTCD when compiled with simd feature)
        group.bench_with_input(BenchmarkId::new("c", &label), &bitrate, |b, &bitrate| {
            let mut error = 0i32;
            // SAFETY: C validates every argument, and it writes its status into the live local
            // `error`.
            let enc: *mut COpusEncoder = unsafe {
                c_opus_encoder_create(SAMPLE_RATE, channels, OPUS_APPLICATION_AUDIO, &mut error)
            };
            assert!(!enc.is_null(), "C encoder_create failed: {error}");
            // SAFETY: `enc` is a live C encoder, and each of these requests reads exactly one
            // `opus_int32`.
            unsafe {
                c_opus_encoder_ctl(enc, OPUS_SET_BITRATE_REQUEST, bitrate);
                c_opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY_REQUEST, 10i32);
            }
            let mut output = vec![0u8; 1500];

            b.iter(|| {
                let mut total_bytes = 0i32;
                for frame in pcm.chunks_exact(frame_samples) {
                    // SAFETY: `enc` is a live C encoder, `frame` holds the `FRAME_SIZE_20MS`
                    // samples per channel C reads, and `output` is writable for its whole length.
                    let len = unsafe {
                        c_opus_encode(
                            enc,
                            frame.as_ptr(),
                            FRAME_SIZE_20MS as i32,
                            output.as_mut_ptr(),
                            output.len() as i32,
                        )
                    };
                    total_bytes += len;
                }
                black_box(total_bytes)
            });

            // SAFETY: `enc` is a live C encoder, and nothing uses it after this call.
            unsafe { c_opus_encoder_destroy(enc) };
        });
    }
    group.finish();
}

fn bench_decode_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("opus_decode_cmp");
    group.sample_size(20);

    let channels = 2i32;
    let num_frames = 50;
    let pcm = generate_pcm(num_frames, channels as usize);

    for &bitrate in &[64000, 128000] {
        let packets = pre_encode_rust(&pcm, channels, bitrate);
        let label = format!("{}kbps_stereo", bitrate / 1000);

        // Rust decoder
        group.bench_with_input(BenchmarkId::new("rust", &label), &packets, |b, packets| {
            let mut decoder = opurs::Decoder::new(
                opurs::SampleRate::Hz48000,
                opurs::Channels::try_from(channels).unwrap(),
            )
            .unwrap();
            let mut out_pcm = vec![0i16; FRAME_SIZE_20MS * channels as usize];

            b.iter(|| {
                let mut total_samples = 0usize;
                for packet in packets {
                    total_samples += decoder.decode(Input::Packet(packet), &mut out_pcm).unwrap();
                }
                black_box(total_samples)
            })
        });

        // C decoder
        group.bench_with_input(BenchmarkId::new("c", &label), &packets, |b, packets| {
            let mut error = 0i32;
            let dec: *mut COpusDecoder =
                // SAFETY: C validates every argument, and it writes its status into the live local
                // `error`.
                unsafe { c_opus_decoder_create(SAMPLE_RATE, channels, &mut error) };
            assert!(!dec.is_null(), "C decoder_create failed: {error}");
            let mut out_pcm = vec![0i16; FRAME_SIZE_20MS * channels as usize];

            b.iter(|| {
                let mut total_samples = 0i32;
                for packet in packets {
                    // SAFETY: `dec` is a live C decoder, `packet` is readable for its whole length,
                    // and `out_pcm` has room for `FRAME_SIZE_20MS` samples per channel.
                    let len = unsafe {
                        c_opus_decode(
                            dec,
                            packet.as_ptr(),
                            packet.len() as i32,
                            out_pcm.as_mut_ptr(),
                            FRAME_SIZE_20MS as i32,
                            0,
                        )
                    };
                    total_samples += len;
                }
                black_box(total_samples)
            });

            // SAFETY: `dec` is a live C decoder, and nothing uses it after this call.
            unsafe { c_opus_decoder_destroy(dec) };
        });
    }
    group.finish();
}

fn bench_encode_mono_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("opus_encode_mono_cmp");
    group.sample_size(20);

    let channels = 1i32;
    let num_frames = 50;
    let pcm = generate_pcm(num_frames, channels as usize);
    let frame_samples = FRAME_SIZE_20MS * channels as usize;

    for &bitrate in &[16000, 64000] {
        let label = format!("{}kbps_voip", bitrate / 1000);

        // Rust encoder
        group.bench_with_input(BenchmarkId::new("rust", &label), &bitrate, |b, &bitrate| {
            let mut encoder = opurs::Encoder::new(
                opurs::SampleRate::Hz48000,
                opurs::Channels::try_from(channels).unwrap(),
                opurs::Application::Voip,
            )
            .unwrap();
            encoder.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
            encoder.set_complexity(Complexity::try_from(10).unwrap());
            let mut output = vec![0u8; 1500];

            b.iter(|| {
                let mut total_bytes = 0usize;
                for frame in pcm.chunks_exact(frame_samples) {
                    total_bytes += encoder.encode(frame, &mut output).unwrap();
                }
                black_box(total_bytes)
            })
        });

        // C encoder
        group.bench_with_input(BenchmarkId::new("c", &label), &bitrate, |b, &bitrate| {
            let mut error = 0i32;
            // SAFETY: C validates every argument, and it writes its status into the live local
            // `error`.
            let enc: *mut COpusEncoder = unsafe {
                c_opus_encoder_create(SAMPLE_RATE, channels, OPUS_APPLICATION_VOIP, &mut error)
            };
            assert!(!enc.is_null(), "C encoder_create failed: {error}");
            // SAFETY: `enc` is a live C encoder, and each of these requests reads exactly one
            // `opus_int32`.
            unsafe {
                c_opus_encoder_ctl(enc, OPUS_SET_BITRATE_REQUEST, bitrate);
                c_opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY_REQUEST, 10i32);
            }
            let mut output = vec![0u8; 1500];

            b.iter(|| {
                let mut total_bytes = 0i32;
                for frame in pcm.chunks_exact(frame_samples) {
                    // SAFETY: `enc` is a live C encoder, `frame` holds the `FRAME_SIZE_20MS`
                    // samples per channel C reads, and `output` is writable for its whole length.
                    let len = unsafe {
                        c_opus_encode(
                            enc,
                            frame.as_ptr(),
                            FRAME_SIZE_20MS as i32,
                            output.as_mut_ptr(),
                            output.len() as i32,
                        )
                    };
                    total_bytes += len;
                }
                black_box(total_bytes)
            });

            // SAFETY: `enc` is a live C encoder, and nothing uses it after this call.
            unsafe { c_opus_encoder_destroy(enc) };
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_encode_comparison,
    bench_decode_comparison,
    bench_encode_mono_comparison,
);
criterion_main!(benches);
