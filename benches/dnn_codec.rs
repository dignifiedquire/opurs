//! End-to-end codec benchmarks for DNN features (DRED, OSCE, Deep PLC)
//! and QEXT (96 kHz).
//!
//! Run with: `cargo bench --features "dnn,builtin-weights" --bench dnn_codec`

#[path = "../tests/test_common/rng.rs"]
mod test_rng;

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use opurs::{Complexity, PacketLoss};
use test_rng::TestRng;

const SAMPLE_RATE: i32 = 48000;
const FRAME_SIZE: usize = 960; // 20ms at 48kHz
const NUM_FRAMES: usize = 50; // 1 second

fn generate_pcm(len: usize, seed: u32) -> Vec<i16> {
    let mut v = Vec::with_capacity(len);
    let mut rng = TestRng::from_iseed(seed);
    for i in 0..len {
        // Simple speech-like signal: low-frequency + some noise
        let t = i as f32 / SAMPLE_RATE as f32;
        let sample = (200.0 * t * std::f32::consts::TAU).sin() * 16000.0;
        let noise = (rng.next_i32() >> 16) as f32 * 0.1;
        v.push((sample + noise).clamp(-32768.0, 32767.0) as i16);
    }
    v
}

fn pre_encode_packets(bitrate: i32) -> Vec<Vec<u8>> {
    let pcm = generate_pcm(FRAME_SIZE * NUM_FRAMES, 42);
    let mut enc = opurs::OpusEncoder::new(
        opurs::SampleRate::Hz48000,
        opurs::Channels::Mono,
        opurs::Application::Voip,
    )
    .unwrap();
    enc.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
    enc.set_complexity(Complexity::try_from(10).unwrap());

    let mut packets = Vec::new();
    let mut output = vec![0u8; 4000];
    for frame in 0..NUM_FRAMES {
        let start = frame * FRAME_SIZE;
        let end = start + FRAME_SIZE;
        let len = enc
            .encode(&pcm[start..end], &mut output)
            .expect("encode failed");
        packets.push(output[..len].to_vec());
    }
    packets
}

// --- DRED encode: vary bitrate × DRED duration ---

#[cfg(feature = "dred")]
fn bench_dred_encode(c: &mut Criterion) {
    let pcm = generate_pcm(FRAME_SIZE * NUM_FRAMES, 42);

    let mut group = c.benchmark_group("dred_encode");

    for &bitrate in &[16000, 32000, 64000] {
        for &dred_dur in &[8, 24, 48] {
            let label = format!("{}kbps_dred{}", bitrate / 1000, dred_dur);
            group.bench_function(BenchmarkId::new("mono", &label), |b| {
                let mut enc = opurs::OpusEncoder::new(
                    opurs::SampleRate::Hz48000,
                    opurs::Channels::Mono,
                    opurs::Application::Voip,
                )
                .unwrap();
                enc.set_bitrate(opurs::Bitrate::try_from(bitrate).unwrap());
                enc.set_complexity(Complexity::try_from(10).unwrap());
                enc.set_packet_loss_perc(PacketLoss::try_from(10).unwrap());
                #[cfg(feature = "builtin-weights")]
                enc.load_dnn_weights().unwrap();
                enc.set_dred_duration(opurs::DredDuration::try_from(dred_dur).unwrap());

                let mut output = vec![0u8; 8000];
                b.iter(|| {
                    for frame in 0..NUM_FRAMES {
                        let start = frame * FRAME_SIZE;
                        let end = start + FRAME_SIZE;
                        let len = enc.encode(&pcm[start..end], &mut output).unwrap();
                        black_box(len);
                    }
                })
            });
        }
    }
    group.finish();
}

// --- OSCE decode: vary bitrate × complexity ---

#[cfg(feature = "osce")]
fn bench_osce_decode(c: &mut Criterion) {
    // Pre-encode VOIP packets at each bitrate (SILK-heavy for OSCE)
    let packets_12k = pre_encode_packets(12000);
    let packets_16k = pre_encode_packets(16000);
    let packets_24k = pre_encode_packets(24000);

    let packet_sets: &[(&str, &[Vec<u8>])] = &[
        ("12kbps", &packets_12k),
        ("16kbps", &packets_16k),
        ("24kbps", &packets_24k),
    ];

    let mut group = c.benchmark_group("osce_decode");

    for &(bitrate_label, packets) in packet_sets {
        for &complexity in &[6, 7, 10] {
            let label = format!("{}_c{}", bitrate_label, complexity);
            let packets = packets.to_vec();
            group.bench_function(BenchmarkId::new("mono", &label), |b| {
                let mut dec =
                    opurs::OpusDecoder::new(opurs::SampleRate::Hz48000, opurs::Channels::Mono)
                        .unwrap();
                dec.set_complexity(Complexity::try_from(complexity).unwrap());
                #[cfg(feature = "builtin-weights")]
                dec.load_dnn_weights().unwrap();
                dec.set_osce_bwe(opurs::OsceBwe::Enabled);

                let mut pcm_out = vec![0i16; FRAME_SIZE];
                b.iter(|| {
                    for pkt in &packets {
                        let n = dec.decode(pkt, &mut pcm_out, FRAME_SIZE as i32, false);
                        let _ = black_box(n);
                    }
                })
            });
        }
    }
    group.finish();
}

// --- Deep PLC: vary complexity × loss rate ---

fn bench_deep_plc(c: &mut Criterion) {
    let packets = pre_encode_packets(16000);

    let mut group = c.benchmark_group("deep_plc");

    for &complexity in &[5, 7, 10] {
        for &loss_pct in &[10, 20, 50] {
            let label = format!("c{}_loss{}pct", complexity, loss_pct);
            let packets = packets.clone();
            // Determine loss pattern: every Nth frame is lost
            let loss_every = 100 / loss_pct;
            group.bench_function(BenchmarkId::new("mono", &label), |b| {
                let mut dec =
                    opurs::OpusDecoder::new(opurs::SampleRate::Hz48000, opurs::Channels::Mono)
                        .unwrap();
                dec.set_complexity(Complexity::try_from(complexity).unwrap());
                #[cfg(feature = "builtin-weights")]
                dec.load_dnn_weights().unwrap();

                let mut pcm_out = vec![0i16; FRAME_SIZE];
                b.iter(|| {
                    for (i, pkt) in packets.iter().enumerate() {
                        if (i + 1) % loss_every == 0 {
                            // Simulate packet loss — empty data triggers PLC
                            let n = dec.decode(&[], &mut pcm_out, FRAME_SIZE as i32, false);
                            let _ = black_box(n);
                        } else {
                            let n = dec.decode(pkt, &mut pcm_out, FRAME_SIZE as i32, false);
                            let _ = black_box(n);
                        }
                    }
                })
            });
        }
    }
    group.finish();
}

// --- QEXT ---

#[cfg(feature = "qext")]
fn bench_qext_encode(c: &mut Criterion) {
    let frame_size_96k: usize = 1920; // 20ms at 96kHz
    let pcm = generate_pcm(frame_size_96k * 2 * NUM_FRAMES, 42); // stereo

    let mut group = c.benchmark_group("qext_encode");
    group.bench_function("320kbps_stereo_96k", |b| {
        let mut enc = opurs::OpusEncoder::new(
            opurs::SampleRate::Hz96000,
            opurs::Channels::Stereo,
            opurs::Application::Audio,
        )
        .unwrap();
        enc.set_bitrate(opurs::Bitrate::BitsPerSecond(320000));
        enc.set_complexity(Complexity::try_from(10).unwrap());
        enc.set_qext(opurs::Qext::Enabled);

        let mut output = vec![0u8; 8000];
        b.iter(|| {
            for frame in 0..NUM_FRAMES {
                let start = frame * frame_size_96k * 2; // stereo
                let end = start + frame_size_96k * 2;
                let len = enc.encode(&pcm[start..end], &mut output).unwrap();
                black_box(len);
            }
        })
    });
    group.finish();
}

#[cfg(feature = "qext")]
fn bench_qext_decode(c: &mut Criterion) {
    let frame_size_96k: usize = 1920;
    let pcm = generate_pcm(frame_size_96k * 2 * NUM_FRAMES, 42);

    let mut enc = opurs::OpusEncoder::new(
        opurs::SampleRate::Hz96000,
        opurs::Channels::Stereo,
        opurs::Application::Audio,
    )
    .unwrap();
    enc.set_bitrate(opurs::Bitrate::BitsPerSecond(320000));
    enc.set_complexity(Complexity::try_from(10).unwrap());
    enc.set_qext(opurs::Qext::Enabled);

    let mut packets = Vec::new();
    let mut output = vec![0u8; 8000];
    for frame in 0..NUM_FRAMES {
        let start = frame * frame_size_96k * 2;
        let end = start + frame_size_96k * 2;
        let len = enc
            .encode(&pcm[start..end], &mut output)
            .expect("encode failed");
        packets.push(output[..len].to_vec());
    }

    let mut group = c.benchmark_group("qext_decode");
    group.bench_function("320kbps_stereo_96k", |b| {
        let mut dec =
            opurs::OpusDecoder::new(opurs::SampleRate::Hz96000, opurs::Channels::Stereo).unwrap();
        let mut pcm_out = vec![0i16; frame_size_96k * 2];
        b.iter(|| {
            for pkt in &packets {
                let n = dec.decode(pkt, &mut pcm_out, frame_size_96k as i32, false);
                let _ = black_box(n);
            }
        })
    });
    group.finish();
}

// Wire up criterion groups based on features
#[cfg(all(feature = "dred", feature = "osce", feature = "qext"))]
criterion_group!(
    benches,
    bench_dred_encode,
    bench_osce_decode,
    bench_deep_plc,
    bench_qext_encode,
    bench_qext_decode,
);

#[cfg(all(feature = "dred", feature = "osce", not(feature = "qext")))]
criterion_group!(
    benches,
    bench_dred_encode,
    bench_osce_decode,
    bench_deep_plc,
);

#[cfg(all(feature = "dred", not(feature = "osce")))]
criterion_group!(benches, bench_dred_encode, bench_deep_plc,);

#[cfg(all(not(feature = "dred"), not(feature = "osce")))]
criterion_group!(benches, bench_deep_plc,);

criterion_main!(benches);
