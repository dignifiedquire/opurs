//! Compares opurs with the C reference end to end, on speech and music from the IETF vectors.
//!
//! The vectors come from `opus_newvectors/`. Both sides select their SIMD level at run time. The
//! time covers coding the whole clip, without creating the codec. Both decoders get the packets of
//! opurs.
//!
//! Run with: `cargo bench -p opurs-tools --bench codec_comparison`

#![allow(unsafe_code, reason = "calls the C reference library")]

#[path = "common/clip.rs"]
mod clip;
#[path = "common/coding.rs"]
mod coding;
#[path = "common/libopus.rs"]
#[expect(dead_code, reason = "no case changes a setting of the C decoder")]
mod libopus;

use clip::{mix_down, read_clip};
use coding::{encode_packets, time_decode, time_encode};
use criterion::{BenchmarkId, Criterion, SamplingMode, criterion_group, criterion_main};
use libopus::{CDecoder, CEncoder};
use libopus_sys::{OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST};
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, Input, Mode, SampleRate,
    packet::Packet,
};

const SAMPLES_PER_MS: usize = 48;
const FRAME_SIZE: usize = 20 * SAMPLES_PER_MS;
const MAX_PACKET: usize = 1500;

const CLIP_START_MS: usize = 5000;
const CLIP_LEN_MS: usize = 5000;

/// The complexities to encode at: a common mobile setting, libopus's default and the maximum.
const COMPLEXITIES: [u8; 3] = [5, 9, 10];

/// A signal and bitrate to code.
struct Case {
    label: &'static str,
    vector: &'static str,
    channels: Channels,
    application: Application,
    bitrate: i32,
    /// The mode the encoder is expected to choose, checked before timing.
    mode: Mode,
}

const CASES: [Case; 4] = [
    Case {
        label: "voice_12k_mono",
        vector: "testvector06.dec",
        channels: Channels::Mono,
        application: Application::Voip,
        bitrate: 12_000,
        mode: Mode::SilkOnly,
    },
    Case {
        label: "voice_32k_mono",
        vector: "testvector06.dec",
        channels: Channels::Mono,
        application: Application::Voip,
        bitrate: 32_000,
        mode: Mode::Hybrid,
    },
    Case {
        label: "music_64k_stereo",
        vector: "testvector01.dec",
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrate: 64_000,
        mode: Mode::CeltOnly,
    },
    Case {
        label: "music_128k_stereo",
        vector: "testvector01.dec",
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrate: 128_000,
        mode: Mode::CeltOnly,
    },
];

impl Case {
    fn frame_len(&self) -> usize {
        FRAME_SIZE * self.channels as usize
    }

    /// Reads the case's clip, mixed down for a mono case.
    fn read_pcm(&self) -> Vec<i16> {
        let clip = read_clip(self.vector, CLIP_START_MS, CLIP_LEN_MS);
        match self.channels {
            Channels::Mono => mix_down(&clip),
            Channels::Stereo => clip.into_flattened(),
        }
    }

    fn create_encoder(&self, complexity: u8) -> Encoder {
        let mut encoder =
            Encoder::new(SampleRate::Hz48000, self.channels, self.application).unwrap();
        encoder.set_bitrate(Bitrate::try_from(self.bitrate).unwrap());
        encoder.set_complexity(Complexity::try_from(complexity).unwrap());
        encoder
    }

    fn create_c_encoder(&self, complexity: u8) -> CEncoder {
        let mut encoder = CEncoder::new(SampleRate::Hz48000, self.channels, self.application);
        encoder.set(OPUS_SET_BITRATE_REQUEST, self.bitrate);
        encoder.set(OPUS_SET_COMPLEXITY_REQUEST, i32::from(complexity));
        encoder
    }

    /// Encodes the clip and checks that the encoder chose the expected mode.
    fn encode_packets(&self) -> Vec<Vec<u8>> {
        let mut encoder = self.create_encoder(10);
        let pcm = self.read_pcm();
        let packets = encode_packets(&pcm, self.frame_len(), MAX_PACKET, |frame, packet| {
            encoder.encode(frame, packet).unwrap()
        });
        let expected = packets
            .iter()
            .filter(|packet| Packet::parse(packet).unwrap().mode() == self.mode)
            .count();
        assert!(
            expected * 10 >= packets.len() * 9,
            "{}: only {expected} of {} packets are {:?}",
            self.label,
            packets.len(),
            self.mode
        );
        packets
    }
}

fn bench_encode(c: &mut Criterion) {
    let mut group = c.benchmark_group("opus_encode_cmp");
    group.sample_size(20).sampling_mode(SamplingMode::Flat);
    for case in &CASES {
        case.encode_packets();
        let pcm = case.read_pcm();
        for complexity in COMPLEXITIES {
            let label = format!("{}_c{complexity}", case.label);

            group.bench_function(BenchmarkId::new("rust", &label), |b| {
                let mut encoder = case.create_encoder(complexity);
                time_encode(b, &pcm, case.frame_len(), MAX_PACKET, |frame, packet| {
                    encoder.encode(frame, packet).unwrap()
                });
            });
            group.bench_function(BenchmarkId::new("c", &label), |b| {
                let mut encoder = case.create_c_encoder(complexity);
                time_encode(b, &pcm, case.frame_len(), MAX_PACKET, |frame, packet| {
                    encoder.encode(frame, packet)
                });
            });
        }
    }
    group.finish();
}

fn bench_decode(c: &mut Criterion) {
    let mut group = c.benchmark_group("opus_decode_cmp");
    group.sample_size(20).sampling_mode(SamplingMode::Flat);
    for case in &CASES {
        let packets = case.encode_packets();
        let channels = case.channels as usize;

        group.bench_function(BenchmarkId::new("rust", case.label), |b| {
            let mut decoder = Decoder::new(SampleRate::Hz48000, case.channels).unwrap();
            time_decode(b, &packets, channels, FRAME_SIZE, |packet, pcm| {
                decoder.decode(Input::Packet(packet), pcm).unwrap()
            });
        });
        group.bench_function(BenchmarkId::new("c", case.label), |b| {
            let mut decoder = CDecoder::new(SampleRate::Hz48000, case.channels);
            time_decode(b, &packets, channels, FRAME_SIZE, |packet, pcm| {
                decoder.decode(Input::Packet(packet), pcm)
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_encode, bench_decode);
criterion_main!(benches);
