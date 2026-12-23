//! End-to-end multistream benchmarks: Rust vs C reference.
//!
//! Run with: `cargo bench -p opurs-tools --bench multistream`

#![allow(unsafe_code, reason = "calls the C reference library")]

#[path = "common/clip.rs"]
#[expect(dead_code, reason = "no case is mono")]
mod clip;

use core::f32::consts::PI;
use std::cell::LazyCell;

use clip::read_clip;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, black_box, criterion_group, criterion_main,
    measurement::WallTime,
};
use libopus_sys::{
    opus_multistream_decode as c_opus_multistream_decode,
    opus_multistream_decoder_create as c_opus_multistream_decoder_create,
    opus_multistream_decoder_destroy as c_opus_multistream_decoder_destroy,
    opus_multistream_encode as c_opus_multistream_encode,
    opus_multistream_encoder_create as c_opus_multistream_encoder_create,
    opus_multistream_encoder_ctl as c_opus_multistream_encoder_ctl,
    opus_multistream_encoder_destroy as c_opus_multistream_encoder_destroy,
    opus_multistream_surround_encoder_create as c_opus_multistream_surround_encoder_create,
};
use opurs::{
    Complexity, Input,
    multistream::{self, Layout, MappingFamily},
};

const SAMPLE_RATE: i32 = 48_000;
const MAX_PACKET: usize = 4000;
const FRAMES_PER_ITER: usize = 50;

#[derive(Clone, Copy)]
struct LayoutCase {
    name: &'static str,
    channels: i32,
    streams: i32,
    coupled_streams: i32,
    mapping: &'static [u8],
}

const MAP_MONO: [u8; 1] = [0];
const MAP_STEREO_DUAL_MONO: [u8; 2] = [0, 1];
const MAP_5_1: [u8; 6] = [0, 4, 1, 2, 3, 5];
const MAP_7_1: [u8; 8] = [0, 6, 1, 2, 3, 4, 5, 7];

const LAYOUT_5_1: LayoutCase = LayoutCase {
    name: "6ch",
    channels: 6,
    streams: 4,
    coupled_streams: 2,
    mapping: &MAP_5_1,
};
const LAYOUT_7_1: LayoutCase = LayoutCase {
    name: "8ch",
    channels: 8,
    streams: 5,
    coupled_streams: 3,
    mapping: &MAP_7_1,
};

const LAYOUTS: [LayoutCase; 3] = [
    LayoutCase {
        name: "1ch",
        channels: 1,
        streams: 1,
        coupled_streams: 0,
        mapping: &MAP_MONO,
    },
    LayoutCase {
        name: "2ch",
        channels: 2,
        streams: 2,
        coupled_streams: 0,
        mapping: &MAP_STEREO_DUAL_MONO,
    },
    LAYOUT_5_1,
];

const FRAME_SIZES: [(usize, &str); 2] = [(480, "10ms"), (960, "20ms")];
const BITRATES: [i32; 3] = [32_000, 96_000, 192_000];

#[derive(Clone, Copy)]
enum EncoderKind {
    Plain,
    /// The channels of mapping family 1 mask each other.
    Surround,
}

#[derive(Clone, Copy)]
struct EncoderCase {
    layout: LayoutCase,
    kind: EncoderKind,
    bitrate: i32,
    complexity: u8,
}

struct MusicCase {
    label: &'static str,
    layout: LayoutCase,
    kind: EncoderKind,
    bitrate: i32,
}

const MUSIC_CASES: [MusicCase; 3] = [
    MusicCase {
        label: "music_5.1",
        layout: LAYOUT_5_1,
        kind: EncoderKind::Surround,
        bitrate: 256_000,
    },
    MusicCase {
        label: "music_7.1",
        layout: LAYOUT_7_1,
        kind: EncoderKind::Surround,
        bitrate: 384_000,
    },
    MusicCase {
        label: "music_6ch",
        layout: LAYOUT_5_1,
        kind: EncoderKind::Plain,
        bitrate: 256_000,
    },
];
const MUSIC_COMPLEXITIES: [u8; 3] = [2, 5, 10];
const MUSIC_FRAME_SIZE: usize = 960;
const MUSIC_START_MS: usize = 4900;
const MUSIC_LEN_MS: usize = 2000;

fn gen_pcm(layout: LayoutCase, frame_size: usize, frames: usize) -> Vec<i16> {
    let channels = layout.channels as usize;
    let samples = frames * frame_size;
    let mut pcm = Vec::with_capacity(samples * channels);
    for i in 0..samples {
        let t = i as f32 / SAMPLE_RATE as f32;
        for ch in 0..channels {
            let freq = 220.0 + 110.0 * ch as f32;
            let amp = 18000.0 - 1000.0 * ch as f32;
            let sample = (f32::sin(2.0 * PI * freq * t) * amp) as i16;
            pcm.push(sample);
        }
    }
    pcm
}

/// Mixes a clip of stereo music up to 5.1 or 7.1 in the Vorbis channel order.
///
/// The center is the mid signal at -3 dB. The side pair is delayed by 12 ms at -6 dB, and the back
/// pair of 7.1 by 24 ms at -9 dB. The last channel is the mid signal below 120 Hz.
fn read_music(layout: LayoutCase) -> Vec<i16> {
    const SIDE_DELAY: usize = 576;
    const BACK_DELAY: usize = 2 * SIDE_DELAY;

    let clip = read_clip("testvector01.dec", MUSIC_START_MS - 24, MUSIC_LEN_MS + 24);
    let smoothing = 1.0 - f32::exp(-2.0 * PI * 120.0 / SAMPLE_RATE as f32);
    let mut low_pass = [0.0f32; 2];
    let mut pcm = Vec::new();
    for i in BACK_DELAY..clip.len() {
        let [left, right] = clip[i].map(f32::from);
        let mid = 0.5 * (left + right);
        low_pass[0] += smoothing * (mid - low_pass[0]);
        low_pass[1] += smoothing * (low_pass[0] - low_pass[1]);
        let side = clip[i - SIDE_DELAY].map(|x| 0.5 * f32::from(x));
        let back = clip[i - BACK_DELAY].map(|x| 0.35 * f32::from(x));
        let mut samples = vec![left, 0.7 * mid, right, side[0], side[1]];
        if layout.channels == 8 {
            samples.extend(back);
        }
        samples.push(low_pass[1]);
        pcm.extend(samples.iter().map(|x| x.round() as i16));
    }
    pcm
}

fn rust_layout(layout: LayoutCase) -> Layout {
    let streams = u8::try_from(layout.streams).unwrap();
    let coupled_streams = u8::try_from(layout.coupled_streams).unwrap();
    Layout::new(streams, coupled_streams, layout.mapping).expect("rust ms layout")
}

fn create_rust_encoder(case: EncoderCase) -> multistream::Encoder {
    let layout = rust_layout(case.layout);
    let rate = opurs::SampleRate::Hz48000;
    let application = opurs::Application::Audio;
    let mut enc = match case.kind {
        EncoderKind::Plain => multistream::Encoder::new(rate, &layout, application),
        EncoderKind::Surround => multistream::Encoder::surround(
            rate,
            case.layout.channels as u8,
            MappingFamily::Vorbis,
            application,
        ),
    }
    .expect("rust ms encoder create");
    assert_eq!(*enc.layout(), layout);
    enc.set_bitrate(opurs::Bitrate::try_from(case.bitrate).unwrap());
    enc.set_complexity(Complexity::try_from(case.complexity).unwrap());
    enc
}

fn create_c_encoder(case: EncoderCase) -> *mut libopus_sys::OpusMSEncoder {
    let layout = case.layout;
    let mut err = 0i32;
    let enc = match case.kind {
        // SAFETY: C validates the counts before it reads the entries of `layout.mapping`, one per
        // channel, and it writes its status into the live local `err`.
        EncoderKind::Plain => unsafe {
            c_opus_multistream_encoder_create(
                SAMPLE_RATE,
                layout.channels,
                layout.streams,
                layout.coupled_streams,
                layout.mapping.as_ptr(),
                libopus_sys::OPUS_APPLICATION_AUDIO,
                &raw mut err,
            )
        },
        EncoderKind::Surround => {
            let (mut streams, mut coupled_streams) = (0i32, 0i32);
            let mut mapping = vec![0u8; layout.mapping.len()];
            // SAFETY: C writes the stream counts and its status into live locals, and one entry per
            // channel into `mapping`, whose length is the channel count.
            let enc = unsafe {
                c_opus_multistream_surround_encoder_create(
                    SAMPLE_RATE,
                    layout.channels,
                    1,
                    &raw mut streams,
                    &raw mut coupled_streams,
                    mapping.as_mut_ptr(),
                    libopus_sys::OPUS_APPLICATION_AUDIO,
                    &raw mut err,
                )
            };
            assert_eq!(
                (streams, coupled_streams, &mapping[..]),
                (layout.streams, layout.coupled_streams, layout.mapping)
            );
            enc
        }
    };
    assert!(!enc.is_null(), "c ms encoder create failed: {err}");
    // SAFETY: `enc` is a live C multistream encoder, and each of these requests reads exactly one
    // `opus_int32`.
    unsafe {
        c_opus_multistream_encoder_ctl(enc, libopus_sys::OPUS_SET_BITRATE_REQUEST, case.bitrate);
        c_opus_multistream_encoder_ctl(
            enc,
            libopus_sys::OPUS_SET_COMPLEXITY_REQUEST,
            i32::from(case.complexity),
        );
    }
    enc
}

fn create_rust_decoder(layout: LayoutCase) -> multistream::Decoder {
    multistream::Decoder::new(opurs::SampleRate::Hz48000, &rust_layout(layout))
        .expect("rust ms decoder create")
}

fn create_c_decoder(layout: LayoutCase) -> *mut libopus_sys::OpusMSDecoder {
    let mut err = 0i32;
    // SAFETY: C validates the counts before it reads the entries of `layout.mapping`, one per
    // channel, and it writes its status into the live local `err`.
    let dec = unsafe {
        c_opus_multistream_decoder_create(
            SAMPLE_RATE,
            layout.channels,
            layout.streams,
            layout.coupled_streams,
            layout.mapping.as_ptr(),
            &raw mut err,
        )
    };
    assert!(!dec.is_null(), "c ms decoder create failed: {err}");
    dec
}

fn pre_encode_rust(case: EncoderCase, frame_size: usize, pcm: &[i16]) -> Vec<Vec<u8>> {
    let channels = case.layout.channels as usize;
    let mut enc = create_rust_encoder(case);
    let mut packets = Vec::new();
    for frame in pcm.chunks_exact(frame_size * channels) {
        let mut out = vec![0u8; MAX_PACKET];
        let len = enc.encode(frame, &mut out).expect("rust ms encode failed");
        assert!(len > 0, "rust ms encode returned zero");
        out.truncate(len);
        packets.push(out);
    }
    packets
}

fn pre_encode_c(case: EncoderCase, frame_size: usize, pcm: &[i16]) -> Vec<Vec<u8>> {
    let channels = case.layout.channels as usize;
    let enc = create_c_encoder(case);
    let mut packets = Vec::new();
    for frame in pcm.chunks_exact(frame_size * channels) {
        let mut out = vec![0u8; MAX_PACKET];
        // SAFETY: `enc` is a live C multistream encoder, `frame` holds the `frame_size` samples per
        // channel C reads, and `out` is writable for its whole length.
        let len = unsafe {
            c_opus_multistream_encode(
                enc,
                frame.as_ptr(),
                frame_size as i32,
                out.as_mut_ptr(),
                out.len() as i32,
            )
        };
        assert!(len > 0, "c ms encode failed: {len}");
        out.truncate(len as usize);
        packets.push(out);
    }
    // SAFETY: `enc` is a live C multistream encoder and is not used again.
    unsafe { c_opus_multistream_encoder_destroy(enc) };
    packets
}

// Criterion skips the closures of the benchmarks a filter leaves out, so their input is not read.
fn bench_encode(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: &str,
    case: EncoderCase,
    frame_size: usize,
    pcm: &LazyCell<Vec<i16>, impl FnOnce() -> Vec<i16>>,
) {
    let channels = case.layout.channels as usize;
    group.bench_function(BenchmarkId::new("rust", id), |b| {
        let pcm: &[i16] = pcm;
        b.iter(|| {
            let mut enc = create_rust_encoder(case);
            let mut out = vec![0u8; MAX_PACKET];
            let mut total = 0usize;
            for frame in pcm.chunks_exact(frame_size * channels) {
                total += enc.encode(frame, &mut out).unwrap();
            }
            black_box(total);
        });
    });

    group.bench_function(BenchmarkId::new("c", id), |b| {
        let pcm: &[i16] = pcm;
        b.iter(|| {
            let enc = create_c_encoder(case);
            let mut out = vec![0u8; MAX_PACKET];
            let mut total = 0i32;
            for frame in pcm.chunks_exact(frame_size * channels) {
                // SAFETY: `enc` is a live C multistream encoder, `frame` holds the `frame_size`
                // samples per channel C reads, and `out` is writable for its whole length.
                total += unsafe {
                    c_opus_multistream_encode(
                        enc,
                        frame.as_ptr(),
                        frame_size as i32,
                        out.as_mut_ptr(),
                        out.len() as i32,
                    )
                };
            }
            // SAFETY: `enc` is a live C multistream encoder and is not used again.
            unsafe { c_opus_multistream_encoder_destroy(enc) };
            black_box(total);
        });
    });
}

fn bench_decode(
    group: &mut BenchmarkGroup<'_, WallTime>,
    id: &str,
    case: EncoderCase,
    frame_size: usize,
    pcm: &LazyCell<Vec<i16>, impl FnOnce() -> Vec<i16>>,
) {
    let layout = case.layout;
    let channels = layout.channels as usize;
    group.bench_function(BenchmarkId::new("rust", id), |b| {
        let packets = pre_encode_rust(case, frame_size, pcm);
        b.iter(|| {
            let mut dec = create_rust_decoder(layout);
            let mut out = vec![0i16; frame_size * channels];
            let mut total = 0usize;
            for packet in &packets {
                total += dec.decode(Input::Packet(packet), &mut out).unwrap();
            }
            black_box(total);
        });
    });

    group.bench_function(BenchmarkId::new("c", id), |b| {
        let packets = pre_encode_c(case, frame_size, pcm);
        b.iter(|| {
            let dec = create_c_decoder(layout);
            let mut out = vec![0i16; frame_size * channels];
            let mut total = 0i32;
            for packet in &packets {
                // SAFETY: `dec` is a live C multistream decoder, `packet` is readable for its whole
                // length, and `out` has room for `frame_size` samples per channel.
                total += unsafe {
                    c_opus_multistream_decode(
                        dec,
                        packet.as_ptr(),
                        packet.len() as i32,
                        out.as_mut_ptr(),
                        frame_size as i32,
                        0,
                    )
                };
            }
            // SAFETY: `dec` is a live C multistream decoder and is not used again.
            unsafe { c_opus_multistream_decoder_destroy(dec) };
            black_box(total);
        });
    });
}

fn bench_multistream_encode_cmp(c: &mut Criterion) {
    let mut group = c.benchmark_group("multistream_encode_cmp");
    group.sample_size(10);

    for layout in LAYOUTS {
        for (frame_size, frame_label) in FRAME_SIZES {
            let pcm = LazyCell::new(|| gen_pcm(layout, frame_size, FRAMES_PER_ITER));
            for bitrate in BITRATES {
                let id = format!("{}/{}/{bitrate}", layout.name, frame_label);
                let case = EncoderCase {
                    layout,
                    kind: EncoderKind::Plain,
                    bitrate,
                    complexity: 10,
                };
                bench_encode(&mut group, &id, case, frame_size, &pcm);
            }
        }
    }

    for music in MUSIC_CASES {
        let pcm = LazyCell::new(|| read_music(music.layout));
        for complexity in MUSIC_COMPLEXITIES {
            let id = format!("{}/20ms/{}_c{complexity}", music.label, music.bitrate);
            let case = EncoderCase {
                layout: music.layout,
                kind: music.kind,
                bitrate: music.bitrate,
                complexity,
            };
            bench_encode(&mut group, &id, case, MUSIC_FRAME_SIZE, &pcm);
        }
    }

    group.finish();
}

fn bench_multistream_decode_cmp(c: &mut Criterion) {
    let mut group = c.benchmark_group("multistream_decode_cmp");
    group.sample_size(10);

    for layout in LAYOUTS {
        for (frame_size, frame_label) in FRAME_SIZES {
            let pcm = LazyCell::new(|| gen_pcm(layout, frame_size, FRAMES_PER_ITER));
            for bitrate in BITRATES {
                let id = format!("{}/{}/{bitrate}", layout.name, frame_label);
                let case = EncoderCase {
                    layout,
                    kind: EncoderKind::Plain,
                    bitrate,
                    complexity: 10,
                };
                bench_decode(&mut group, &id, case, frame_size, &pcm);
            }
        }
    }

    for music in MUSIC_CASES {
        let pcm = LazyCell::new(|| read_music(music.layout));
        let id = format!("{}/20ms/{}", music.label, music.bitrate);
        let case = EncoderCase {
            layout: music.layout,
            kind: music.kind,
            bitrate: music.bitrate,
            complexity: 10,
        };
        bench_decode(&mut group, &id, case, MUSIC_FRAME_SIZE, &pcm);
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_multistream_encode_cmp,
    bench_multistream_decode_cmp
);
criterion_main!(benches);
