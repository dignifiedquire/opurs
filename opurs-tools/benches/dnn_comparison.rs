//! End-to-end DNN feature comparison: Rust vs C reference.
//!
//! Benchmarks DRED encoding, OSCE decoding, Deep PLC, and QEXT (when enabled)
//! against the C reference compiled via libopus-sys.
//!
//! The time covers coding the whole clip, without creating the codec. Both decoders get the packets
//! of opurs. Each case first checks that the codec uses its feature.
//!
//! Run with: `cargo bench -p opurs-tools --features dnn --bench dnn_comparison`
//! For QEXT: `cargo bench -p opurs-tools --features "dnn,qext" --bench dnn_comparison`

#![allow(unsafe_code, reason = "calls the C reference library")]

#[path = "common/coding.rs"]
mod coding;
#[path = "common/libopus.rs"]
mod libopus;
#[path = "../../tests/test_common/rng.rs"]
mod test_rng;

use std::{cell::LazyCell, f32::consts::TAU};

use coding::{encode_packets, time_decode, time_encode};
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main, measurement::WallTime,
};
use libopus::{CDecoder, CEncoder};
use libopus_sys::{
    OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST, OPUS_SET_DRED_DURATION_REQUEST,
    OPUS_SET_OSCE_BWE_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
};
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, DredDuration, Encoder, Input, OsceBwe,
    PacketLoss, SampleRate,
    internals::{DRED_EXTENSION_ID, parse_extensions},
    packet::Packet,
};
use test_rng::TestRng;

const SAMPLE_RATE: i32 = 48000;
const FRAME_SIZE: usize = 960; // 20ms at 48kHz
const NUM_FRAMES: usize = 50;
const MAX_PACKET: usize = 8000;

#[cfg(feature = "qext")]
const QEXT_FRAME_SIZE: usize = 1920; // 20ms at 96kHz
#[cfg(feature = "qext")]
const QEXT_FRAME_LEN: usize = 2 * QEXT_FRAME_SIZE;
#[cfg(feature = "qext")]
const QEXT_EXTENSION_ID: u8 = 124;
#[cfg(feature = "qext")]
const QEXT_CONFIG: &str = "320kbps_stereo_96k";

/// A decoder of opurs or libopus, for mono at 48 kHz.
trait MonoDecoder {
    fn create() -> Self;
    fn set_complexity(&mut self, complexity: u8);
    fn set_bwe(&mut self, bwe: OsceBwe);
    fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> usize;
}

impl MonoDecoder for Decoder {
    fn create() -> Self {
        let mut decoder = Self::new(SampleRate::Hz48000, Channels::Mono).unwrap();
        decoder.load_dnn_weights().unwrap();
        decoder
    }

    fn set_complexity(&mut self, complexity: u8) {
        self.set_complexity(Complexity::try_from(complexity).unwrap());
    }

    fn set_bwe(&mut self, bwe: OsceBwe) {
        self.set_osce_bwe(bwe);
    }

    fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> usize {
        self.decode(input, pcm).unwrap()
    }
}

impl MonoDecoder for CDecoder {
    fn create() -> Self {
        Self::new(SampleRate::Hz48000, Channels::Mono)
    }

    fn set_complexity(&mut self, complexity: u8) {
        self.set(OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity));
    }

    fn set_bwe(&mut self, bwe: OsceBwe) {
        self.set(OPUS_SET_OSCE_BWE_REQUEST, bwe as i32);
    }

    fn decode(&mut self, input: Input<'_>, pcm: &mut [i16]) -> usize {
        self.decode(input, pcm)
    }
}

fn generate_pcm(len: usize, seed: u32) -> Vec<i16> {
    let mut v = Vec::with_capacity(len);
    let mut rng = TestRng::from_iseed(seed);
    for i in 0..len {
        let t = i as f32 / SAMPLE_RATE as f32;
        let sample = (200.0 * t * TAU).sin() * 16000.0;
        let noise = (rng.next_i32() >> 16) as f32 * 0.1;
        v.push((sample + noise).clamp(-32768.0, 32767.0) as i16);
    }
    v
}

fn pre_encode_packets(bitrate: i32) -> Vec<Vec<u8>> {
    let pcm = generate_pcm(FRAME_SIZE * NUM_FRAMES, 42);
    let mut enc = create_encoder(bitrate);
    encode_packets(&pcm, FRAME_SIZE, MAX_PACKET, |frame, packet| {
        enc.encode(frame, packet).unwrap()
    })
}

fn create_encoder(bitrate: i32) -> Encoder {
    let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip).unwrap();
    enc.set_bitrate(Bitrate::try_from(bitrate).unwrap());
    enc.set_complexity(Complexity::try_from(10).unwrap());
    enc
}

/// Times an encoder after checking that its packets carry `extension`.
fn bench_encode<E: FnMut(&[i16], &mut [u8]) -> usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    pcm: &[i16],
    extension: u8,
    create: impl Fn() -> E,
) {
    let frame_len = pcm.len() / NUM_FRAMES;
    let check = LazyCell::new(|| {
        let packets = encode_packets(pcm, frame_len, MAX_PACKET, create());
        check_extension(&packets, extension);
    });
    group.bench_function(id, |b| {
        LazyCell::force(&check);
        time_encode(b, pcm, frame_len, MAX_PACKET, create());
    });
}

/// Checks that every packet carries the extension `id`.
fn check_extension(packets: &[Vec<u8>], id: u8) {
    let count = packets
        .iter()
        .map(|packet| Packet::parse(packet).unwrap())
        .map(|packet| parse_extensions(packet.padding(), usize::MAX, packet.frames().len()))
        .filter(|extensions| extensions.as_ref().unwrap().iter().any(|e| e.id == id))
        .count();
    assert_eq!(count, packets.len(), "packets with the extension {id}");
}

/// Checks that two decoders return different audio for `inputs`.
fn check_audio_differs<D: MonoDecoder>(inputs: &[Input<'_>], decoders: [D; 2], feature: &str) {
    let [a, b] = decoders.map(|mut decoder| {
        let mut pcm = vec![0; FRAME_SIZE * inputs.len()];
        for (input, frame) in inputs.iter().zip(pcm.chunks_exact_mut(FRAME_SIZE)) {
            assert_eq!(decoder.decode(*input, frame), FRAME_SIZE);
        }
        pcm
    });
    assert!(a != b, "{feature} does not change the audio");
}

// --- DRED encode comparison: vary bitrate × DRED duration ---

fn bench_dred_encode_cmp(c: &mut Criterion) {
    let pcm = generate_pcm(FRAME_SIZE * NUM_FRAMES, 42);

    let mut group = c.benchmark_group("dred_encode_cmp");

    for bitrate in [24000, 32000, 64000] {
        for dred_dur in [8, 24, 48] {
            let config = format!("{}kbps_dred{}", bitrate / 1000, dred_dur);

            let id = BenchmarkId::new("rust", &config);
            bench_encode(&mut group, id, &pcm, DRED_EXTENSION_ID, || {
                let mut enc = create_encoder(bitrate);
                enc.set_packet_loss(PacketLoss::try_from(10).unwrap());
                enc.load_dnn_weights().unwrap();
                enc.set_dred_duration(DredDuration::try_from(dred_dur).unwrap());
                move |frame: &[i16], packet: &mut [u8]| enc.encode(frame, packet).unwrap()
            });

            let id = BenchmarkId::new("c", &config);
            bench_encode(&mut group, id, &pcm, DRED_EXTENSION_ID, || {
                let mut enc = CEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip);
                enc.set(OPUS_SET_BITRATE_REQUEST, bitrate);
                enc.set(OPUS_SET_COMPLEXITY_REQUEST, 10);
                enc.set(OPUS_SET_PACKET_LOSS_PERC_REQUEST, 10);
                enc.set(OPUS_SET_DRED_DURATION_REQUEST, i32::from(dred_dur));
                move |frame: &[i16], packet: &mut [u8]| enc.encode(frame, packet)
            });
        }
    }
    group.finish();
}

// --- OSCE decode comparison: vary bitrate × complexity ---

/// Times a decoder with OSCE after checking that the enhancer and an enabled `bwe` run.
fn bench_osce_decode<D: MonoDecoder>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    packets: &[Vec<u8>],
    complexity: u8,
    bwe: OsceBwe,
) {
    let create = |complexity, bwe| {
        let mut decoder = D::create();
        decoder.set_complexity(complexity);
        decoder.set_bwe(bwe);
        decoder
    };
    let inputs: Vec<_> = packets.iter().map(|packet| Input::Packet(packet)).collect();
    let check = LazyCell::new(|| {
        // The enhancer runs from complexity 6.
        let decoders = [complexity, 5].map(|complexity| create(complexity, bwe));
        check_audio_differs(&inputs, decoders, "the enhancer");
        if bwe == OsceBwe::Enabled {
            let decoders = [bwe, OsceBwe::Disabled].map(|bwe| create(complexity, bwe));
            check_audio_differs(&inputs, decoders, "the bandwidth extension");
        }
    });
    group.bench_function(id, |b| {
        LazyCell::force(&check);
        let mut decoder = create(complexity, bwe);
        time_decode(b, &inputs, 1, FRAME_SIZE, |input, pcm| {
            decoder.decode(*input, pcm)
        });
    });
}

fn bench_osce_decode_cmp(c: &mut Criterion) {
    let mut group = c.benchmark_group("osce_decode_cmp");

    // The higher bitrates use the hybrid mode, and it has no bandwidth extension.
    for (bitrate, bwe) in [
        (12000, OsceBwe::Enabled),
        (16000, OsceBwe::Disabled),
        (24000, OsceBwe::Disabled),
    ] {
        let packets = pre_encode_packets(bitrate);
        for complexity in [6, 7, 10] {
            let config = format!("{}kbps_c{}", bitrate / 1000, complexity);
            let id = BenchmarkId::new("rust", &config);
            bench_osce_decode::<Decoder>(&mut group, id, &packets, complexity, bwe);
            let id = BenchmarkId::new("c", &config);
            bench_osce_decode::<CDecoder>(&mut group, id, &packets, complexity, bwe);
        }
    }
    group.finish();
}

// --- Deep PLC comparison: vary complexity × loss rate ---

/// Times a decoder with losses after checking that deep PLC conceals the first one.
fn bench_deep_plc<D: MonoDecoder>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: BenchmarkId,
    inputs: &[Input<'_>],
    complexity: u8,
) {
    let create = || {
        let mut decoder = D::create();
        decoder.set_complexity(complexity);
        decoder
    };
    let check = LazyCell::new(|| {
        let first_loss = inputs.iter().position(|input| *input == Input::Lost);
        let received = &inputs[..first_loss.unwrap()];
        let mut pcm = vec![0; FRAME_SIZE];
        // Only the complexity at the loss selects deep PLC, from 5.
        let decoders = [complexity, 4].map(|loss_complexity| {
            let mut decoder = create();
            for input in received {
                decoder.decode(*input, &mut pcm);
            }
            decoder.set_complexity(loss_complexity);
            decoder
        });
        check_audio_differs(&[Input::Lost], decoders, "deep PLC");
    });
    group.bench_function(id, |b| {
        LazyCell::force(&check);
        let mut decoder = create();
        time_decode(b, inputs, 1, FRAME_SIZE, |input, pcm| {
            decoder.decode(*input, pcm)
        });
    });
}

fn bench_deep_plc_cmp(c: &mut Criterion) {
    let packets = pre_encode_packets(16000);

    let mut group = c.benchmark_group("deep_plc_cmp");

    for complexity in [5, 7, 10] {
        for loss_pct in [10, 20, 50] {
            let config = format!("c{}_loss{}pct", complexity, loss_pct);
            let loss_every = 100 / loss_pct;
            let inputs: Vec<_> = packets
                .iter()
                .enumerate()
                .map(|(i, packet)| match (i + 1) % loss_every {
                    0 => Input::Lost,
                    _ => Input::Packet(packet),
                })
                .collect();

            let id = BenchmarkId::new("rust", &config);
            bench_deep_plc::<Decoder>(&mut group, id, &inputs, complexity);
            let id = BenchmarkId::new("c", &config);
            bench_deep_plc::<CDecoder>(&mut group, id, &inputs, complexity);
        }
    }
    group.finish();
}

// --- QEXT comparison ---

#[cfg(feature = "qext")]
fn create_qext_encoder() -> Encoder {
    let mut enc = Encoder::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio).unwrap();
    enc.set_bitrate(Bitrate::try_from(320000).unwrap());
    enc.set_complexity(Complexity::try_from(10).unwrap());
    enc.set_qext(opurs::Qext::Enabled);
    enc
}

#[cfg(feature = "qext")]
fn bench_qext_encode_cmp(c: &mut Criterion) {
    let pcm = generate_pcm(QEXT_FRAME_LEN * NUM_FRAMES, 42);

    let mut group = c.benchmark_group("qext_encode_cmp");

    let id = BenchmarkId::new("rust", QEXT_CONFIG);
    bench_encode(&mut group, id, &pcm, QEXT_EXTENSION_ID, || {
        let mut enc = create_qext_encoder();
        move |frame: &[i16], packet: &mut [u8]| enc.encode(frame, packet).unwrap()
    });

    let id = BenchmarkId::new("c", QEXT_CONFIG);
    bench_encode(&mut group, id, &pcm, QEXT_EXTENSION_ID, || {
        let mut enc = CEncoder::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio);
        enc.set(OPUS_SET_BITRATE_REQUEST, 320000);
        enc.set(OPUS_SET_COMPLEXITY_REQUEST, 10);
        enc.set(libopus_sys::OPUS_SET_QEXT_REQUEST, 1);
        move |frame: &[i16], packet: &mut [u8]| enc.encode(frame, packet)
    });

    group.finish();
}

#[cfg(feature = "qext")]
fn bench_qext_decode_cmp(c: &mut Criterion) {
    let pcm = generate_pcm(QEXT_FRAME_LEN * NUM_FRAMES, 42);
    let mut enc = create_qext_encoder();
    let packets = encode_packets(&pcm, QEXT_FRAME_LEN, MAX_PACKET, |frame, packet| {
        enc.encode(frame, packet).unwrap()
    });
    check_extension(&packets, QEXT_EXTENSION_ID);

    let mut group = c.benchmark_group("qext_decode_cmp");

    group.bench_function(BenchmarkId::new("rust", QEXT_CONFIG), |b| {
        let mut dec = Decoder::new(SampleRate::Hz96000, Channels::Stereo).unwrap();
        time_decode(b, &packets, 2, QEXT_FRAME_SIZE, |packet, pcm| {
            dec.decode(Input::Packet(packet), pcm).unwrap()
        });
    });

    group.bench_function(BenchmarkId::new("c", QEXT_CONFIG), |b| {
        let mut dec = CDecoder::new(SampleRate::Hz96000, Channels::Stereo);
        time_decode(b, &packets, 2, QEXT_FRAME_SIZE, |packet, pcm| {
            dec.decode(Input::Packet(packet), pcm)
        });
    });

    group.finish();
}

// Wire up based on features
#[cfg(feature = "qext")]
criterion_group!(
    benches,
    bench_dred_encode_cmp,
    bench_osce_decode_cmp,
    bench_deep_plc_cmp,
    bench_qext_encode_cmp,
    bench_qext_decode_cmp,
);

#[cfg(not(feature = "qext"))]
criterion_group!(
    benches,
    bench_dred_encode_cmp,
    bench_osce_decode_cmp,
    bench_deep_plc_cmp,
);

criterion_main!(benches);
