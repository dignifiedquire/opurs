//! Compares opurs with the C reference end to end, on speech and music from the IETF vectors.
//!
//! The vectors come from `opus_newvectors/`. Both sides select their SIMD level at run time.
//!
//! Run with: `cargo bench -p opurs-tools --bench codec_comparison`

use std::{path::Path, ptr::NonNull};

use criterion::{BenchmarkId, Criterion, SamplingMode, black_box, criterion_group, criterion_main};
use libopus_sys as c;
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, Input, Mode, SampleRate,
    packet::Packet,
};

const SAMPLES_PER_MS: usize = 48;
const FRAME_SIZE: usize = 20 * SAMPLES_PER_MS;
const MAX_PACKET: usize = 1500;

const CLIP_START: usize = 5000 * SAMPLES_PER_MS;
const CLIP_LEN: usize = 5000 * SAMPLES_PER_MS;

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
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../opus_newvectors")
            .join(self.vector);
        let bytes =
            std::fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        let stereo = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .skip(CLIP_START)
            .take(CLIP_LEN)
            .map(|b| {
                [
                    i16::from_le_bytes([b[0], b[1]]),
                    i16::from_le_bytes([b[2], b[3]]),
                ]
            });
        match self.channels {
            Channels::Mono => stereo.map(|[l, r]| l.midpoint(r)).collect(),
            Channels::Stereo => stereo.flatten().collect(),
        }
    }

    fn create_encoder(&self, complexity: u8) -> Encoder {
        let mut encoder =
            Encoder::new(SampleRate::Hz48000, self.channels, self.application).unwrap();
        encoder.set_bitrate(Bitrate::try_from(self.bitrate).unwrap());
        encoder.set_complexity(Complexity::try_from(complexity).unwrap());
        encoder
    }

    /// Encodes the clip and checks that the encoder chose the expected mode.
    fn encode_packets(&self) -> Vec<Vec<u8>> {
        let mut encoder = self.create_encoder(10);
        let mut out = vec![0; MAX_PACKET];
        let packets: Vec<Vec<u8>> = self
            .read_pcm()
            .chunks_exact(self.frame_len())
            .map(|frame| {
                let len = encoder.encode(frame, &mut out).unwrap();
                out[..len].to_vec()
            })
            .collect();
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

struct CEncoder(NonNull<c::OpusEncoder>);

impl CEncoder {
    fn new(case: &Case, complexity: u8) -> CEncoder {
        let mut error = 0;
        // SAFETY: the arguments are plain integers, and `error` outlives the call.
        let encoder = unsafe {
            c::opus_encoder_create(
                48000,
                case.channels as i32,
                case.application as i32,
                &mut error,
            )
        };
        let encoder = NonNull::new(encoder).expect("the C encoder is created");
        // SAFETY: `encoder` was just created, and each request takes one `opus_int32` by value.
        unsafe {
            c::opus_encoder_ctl(encoder.as_ptr(), c::OPUS_SET_BITRATE_REQUEST, case.bitrate);
            c::opus_encoder_ctl(
                encoder.as_ptr(),
                c::OPUS_SET_COMPLEXITY_REQUEST,
                i32::from(complexity),
            );
        }
        CEncoder(encoder)
    }

    fn encode(&mut self, frame: &[i16], out: &mut [u8]) -> i32 {
        // SAFETY: the encoder is live, every caller passes `FRAME_SIZE` samples per channel in
        // `frame`, and `out` is writable for the length given.
        unsafe {
            c::opus_encode(
                self.0.as_ptr(),
                frame.as_ptr(),
                FRAME_SIZE as i32,
                out.as_mut_ptr(),
                out.len() as i32,
            )
        }
    }
}

impl Drop for CEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `opus_encoder_create` and is destroyed only here.
        unsafe { c::opus_encoder_destroy(self.0.as_ptr()) }
    }
}

struct CDecoder(NonNull<c::OpusDecoder>);

impl CDecoder {
    fn new(channels: Channels) -> CDecoder {
        let mut error = 0;
        // SAFETY: the arguments are plain integers, and `error` outlives the call.
        let decoder = unsafe { c::opus_decoder_create(48000, channels as i32, &mut error) };
        CDecoder(NonNull::new(decoder).expect("the C decoder is created"))
    }

    fn decode(&mut self, packet: &[u8], out: &mut [i16]) -> i32 {
        // SAFETY: the decoder is live, `packet` is readable for the length given, and every caller
        // passes room for `FRAME_SIZE` samples per channel in `out`.
        unsafe {
            c::opus_decode(
                self.0.as_ptr(),
                packet.as_ptr(),
                packet.len() as i32,
                out.as_mut_ptr(),
                FRAME_SIZE as i32,
                0,
            )
        }
    }
}

impl Drop for CDecoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `opus_decoder_create` and is destroyed only here.
        unsafe { c::opus_decoder_destroy(self.0.as_ptr()) }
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
            let mut out = vec![0; MAX_PACKET];

            group.bench_function(BenchmarkId::new("rust", &label), |b| {
                let mut encoder = case.create_encoder(complexity);
                b.iter(|| {
                    for frame in pcm.chunks_exact(case.frame_len()) {
                        black_box(encoder.encode(frame, &mut out).unwrap());
                    }
                })
            });
            group.bench_function(BenchmarkId::new("c", &label), |b| {
                let mut encoder = CEncoder::new(case, complexity);
                b.iter(|| {
                    for frame in pcm.chunks_exact(case.frame_len()) {
                        assert!(black_box(encoder.encode(frame, &mut out)) > 0);
                    }
                })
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
        let mut out = vec![0; case.frame_len()];

        group.bench_function(BenchmarkId::new("rust", case.label), |b| {
            let mut decoder = Decoder::new(SampleRate::Hz48000, case.channels).unwrap();
            b.iter(|| {
                for packet in &packets {
                    black_box(decoder.decode(Input::Packet(packet), &mut out).unwrap());
                }
            })
        });
        group.bench_function(BenchmarkId::new("c", case.label), |b| {
            let mut decoder = CDecoder::new(case.channels);
            b.iter(|| {
                for packet in &packets {
                    assert!(black_box(decoder.decode(packet, &mut out)) > 0);
                }
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_encode, bench_decode);
criterion_main!(benches);
