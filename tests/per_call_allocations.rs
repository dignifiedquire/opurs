//! Checks that coding calls allocate no heap memory once a codec has coded a frame of their size.

#![allow(unsafe_code, reason = "implements a global allocator that counts")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
use opurs::OsceBwe;
#[cfg(feature = "qext")]
use opurs::Qext;
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use opurs::internals::select_arch;
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, FrameDuration, InbandFec, Input,
    PacketLoss, RateControl, SampleRate, custom,
    multistream::{self, MappingFamily},
    packet::{Packet, Repacketizer, split_multistream},
    projection,
};
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use opurs::{
    DredDuration,
    dred::{Dred, DredDecoder, Processing},
};

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, counting the allocations a thread makes inside [`count_allocations`].
struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

impl CountingAllocator {
    fn record() {
        // A thread being torn down has no counters left, and is not counting.
        let _ = COUNTING.try_with(|counting| {
            if counting.get() {
                ALLOCATIONS.with(|count| count.set(count.get() + 1));
            }
        });
    }
}

// SAFETY: every method forwards its arguments unchanged to `System`, and `System` upholds the
// `GlobalAlloc` contract. The counters never affect the memory handed out.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: the caller upholds `alloc`'s contract for `layout`, as `System` requires.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record();
        // SAFETY: the caller upholds `alloc_zeroed`'s contract for `layout`, as `System` requires.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller passes a block this allocator returned for `layout`, and every such
        // block comes from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        // SAFETY: the caller passes a block this allocator returned for `layout` and a valid
        // `new_size`, and every such block comes from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Runs `f` and returns the heap allocations it made on this thread.
fn count_allocations(f: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|count| count.set(0));
    COUNTING.with(|counting| counting.set(true));
    f();
    COUNTING.with(|counting| counting.set(false));
    ALLOCATIONS.with(Cell::get)
}

/// Returns `frames` frames of `frame` samples per channel, mixing tones, noise and silence.
fn signal(frames: usize, frame: usize, channels: usize) -> Vec<Vec<f32>> {
    let mut seed = 0x1234_5678u32;
    let mut phase = 0.0f64;
    (0..frames)
        .map(|index| {
            let mut out = Vec::with_capacity(frame * channels);
            for _ in 0..frame {
                phase += 0.011 + 0.003 * (index % 5) as f64;
                for c in 0..channels {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                    let tone = (phase * (1.0 + 0.3 * c as f64)).sin() as f32;
                    out.push(match index % 9 {
                        7 => 0.0,
                        3 => (tone + noise).clamp(-1.0, 1.0),
                        _ => 0.4 * tone + 0.05 * noise,
                    });
                }
            }
            out
        })
        .collect()
}

/// An encoder setup whose bitrates move it between SILK, hybrid and CELT packets.
struct Stream {
    rate: SampleRate,
    channels: Channels,
    application: Application,
    bitrates: [i32; 3],
    duration: FrameDuration,
    ms: usize,
}

impl Stream {
    fn frame(&self) -> usize {
        i32::from(self.rate) as usize * self.ms / 1000
    }
}

const STREAMS: [Stream; 5] = [
    Stream {
        rate: SampleRate::Hz16000,
        channels: Channels::Mono,
        application: Application::Voip,
        bitrates: [10_000, 16_000, 24_000],
        duration: FrameDuration::Ms20,
        ms: 20,
    },
    Stream {
        rate: SampleRate::Hz48000,
        channels: Channels::Mono,
        application: Application::Voip,
        bitrates: [12_000, 40_000, 20_000],
        duration: FrameDuration::Ms20,
        ms: 20,
    },
    Stream {
        rate: SampleRate::Hz48000,
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrates: [24_000, 96_000, 48_000],
        duration: FrameDuration::Ms10,
        ms: 10,
    },
    Stream {
        rate: SampleRate::Hz48000,
        channels: Channels::Stereo,
        application: Application::Audio,
        bitrates: [64_000, 32_000, 128_000],
        duration: FrameDuration::Ms60,
        ms: 60,
    },
    Stream {
        rate: SampleRate::Hz8000,
        channels: Channels::Stereo,
        application: Application::Voip,
        bitrates: [8_000, 16_000, 12_000],
        duration: FrameDuration::Ms40,
        ms: 40,
    },
];

fn encode(stream: &Stream) -> Vec<Vec<u8>> {
    let mut encoder =
        Encoder::new(stream.rate, stream.channels, stream.application).expect("encoder");
    encoder.set_frame_duration(Some(stream.duration));
    encoder.set_inband_fec(InbandFec::Enabled);
    encoder.set_packet_loss(PacketLoss::try_from(20).expect("valid loss"));
    let mut packet = [0u8; 4000];
    signal(24, stream.frame(), i32::from(stream.channels) as usize)
        .iter()
        .enumerate()
        .map(|(i, pcm)| {
            encoder.set_bitrate(Bitrate::try_from(stream.bitrates[i / 8]).expect("valid bitrate"));
            let len = encoder.encode_float(pcm, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect()
}

/// Decodes `packets`, concealing some and recovering others from FEC, and counts allocations.
fn decode_with_losses(
    decoder: &mut Decoder,
    packets: &[Vec<u8>],
    frame: usize,
    channels: Channels,
) -> usize {
    let channels = i32::from(channels) as usize;
    let mut pcm = vec![0.0f32; 5760 * channels];
    count_allocations(|| {
        for (i, packet) in packets.iter().enumerate() {
            match i % 6 {
                2 => decoder.decode_float(Input::Lost, &mut pcm[..frame * channels]),
                3 => decoder.decode_float(Input::Fec(packet), &mut pcm[..frame * channels]),
                _ => decoder.decode_float(Input::Packet(packet), &mut pcm),
            }
            .expect("decode");
        }
    })
}

/// Returns `frames` as 16-bit and as 24-bit integer samples.
fn to_integers(frames: &[Vec<f32>]) -> (Vec<Vec<i16>>, Vec<Vec<i32>>) {
    let frames16 = frames
        .iter()
        .map(|pcm| pcm.iter().map(|&x| (x * 32_767.0) as i16).collect())
        .collect();
    let frames24 = frames
        .iter()
        .map(|pcm| pcm.iter().map(|&x| (x * 8_388_607.0) as i32).collect())
        .collect();
    (frames16, frames24)
}

#[test]
fn opus_encoding_allocates_nothing() {
    for stream in &STREAMS {
        for rate_control in [RateControl::Vbr, RateControl::Cbr] {
            let frames = signal(24, stream.frame(), i32::from(stream.channels) as usize);
            let (frames16, frames24) = to_integers(&frames);
            let mut encoder =
                Encoder::new(stream.rate, stream.channels, stream.application).expect("encoder");
            encoder.set_frame_duration(Some(stream.duration));
            encoder.set_inband_fec(InbandFec::Enabled);
            encoder.set_packet_loss(PacketLoss::try_from(20).expect("valid loss"));
            encoder.set_rate_control(rate_control);
            let mut packet = [0u8; 4000];
            encoder.encode(&frames16[0], &mut packet).expect("encode");
            let allocations = count_allocations(|| {
                for (i, pcm) in frames.iter().enumerate() {
                    let bitrate = Bitrate::try_from(stream.bitrates[i / 8]).expect("valid bitrate");
                    encoder.set_bitrate(bitrate);
                    match i % 3 {
                        0 => encoder.encode(&frames16[i], &mut packet),
                        1 => encoder.encode24(&frames24[i], &mut packet),
                        _ => encoder.encode_float(pcm, &mut packet),
                    }
                    .expect("encode");
                }
            });
            assert_eq!(
                allocations, 0,
                "{:?} {:?} {} ms {rate_control:?}",
                stream.rate, stream.channels, stream.ms
            );
        }
    }
}

#[test]
fn repacketizing_and_reading_allocate_nothing_for_any_number_of_extensions() {
    for count in [10, 10_000] {
        let extensions = [0x07, b'x'].repeat(count);
        let mut packet = vec![0xE3, 0x41];
        packet.resize(2 + extensions.len() / 254, 255);
        packet.push((extensions.len() % 254) as u8);
        packet.extend(extensions);
        let mut repacketizer = Repacketizer::new();
        for _ in 0..3 {
            repacketizer.push(&packet).expect("push");
        }
        let mut out = vec![0; 4 * packet.len()];
        let mut read = 0;
        let allocations = count_allocations(|| {
            let len = repacketizer.emit(0..3, &mut out).expect("emit");
            let packet = Packet::parse(&out[..len]).expect("packet");
            read = packet.extensions().filter(Result::is_ok).count();
        });
        assert_eq!(read, 3 * count);
        assert_eq!(allocations, 0, "{count} extensions");
    }
}

#[test]
fn splitting_a_multistream_packet_allocates_nothing() {
    let packet = [0xf8, 2, 1, 2, 0xf8, 2, 3, 4, 0xf8, 5, 6];
    let mut repacketizer = Repacketizer::new();
    repacketizer.push(&packet).expect("push");
    let mut out = [0; 3];
    let mut written = 0;
    let allocations = count_allocations(|| {
        for stream in split_multistream(&packet, 3).expect("split") {
            repacketizer.clear();
            repacketizer.push_packet(&stream).expect("push");
            written += repacketizer.emit(0..1, &mut out).expect("emit");
        }
    });
    assert_eq!(written, 9);
    assert_eq!(allocations, 0);
}

#[cfg(feature = "qext")]
#[test]
fn qext_encoding_allocates_nothing() {
    for (rate, ms) in [
        (SampleRate::Hz48000, 20),
        (SampleRate::Hz48000, 60),
        (SampleRate::Hz96000, 20),
    ] {
        let frame = i32::from(rate) as usize * ms / 1000;
        let frames = signal(12, frame, 2);
        let mut encoder =
            Encoder::new(rate, Channels::Stereo, Application::Audio).expect("encoder");
        encoder.set_qext(Qext::Enabled);
        encoder.set_bitrate(Bitrate::try_from(320_000).expect("valid bitrate"));
        let mut packet = [0u8; 8000];
        encoder
            .encode_float(&frames[0], &mut packet)
            .expect("encode");
        let allocations = count_allocations(|| {
            for pcm in &frames {
                encoder.encode_float(pcm, &mut packet).expect("encode");
            }
        });
        assert_eq!(allocations, 0, "{rate:?} {ms} ms");
    }
}

#[test]
fn integer_decoding_allocates_nothing() {
    for stream in &STREAMS {
        let packets = encode(stream);
        let channels = i32::from(stream.channels) as usize;
        let len = stream.frame() * channels;
        let mut decoder = Decoder::new(stream.rate, stream.channels).expect("decoder");
        let mut pcm16 = vec![0i16; 5760 * channels];
        let mut pcm24 = vec![0i32; 5760 * channels];
        decoder
            .decode(Input::Packet(&packets[0]), &mut pcm16)
            .expect("decode");
        let allocations = count_allocations(|| {
            for (i, packet) in packets.iter().enumerate() {
                match i % 6 {
                    0 => decoder.decode(Input::Packet(packet), &mut pcm16),
                    1 => decoder.decode24(Input::Packet(packet), &mut pcm24),
                    2 => decoder.decode(Input::Lost, &mut pcm16[..len]),
                    3 => decoder.decode24(Input::Fec(packet), &mut pcm24[..len]),
                    4 => decoder.decode24(Input::Lost, &mut pcm24[..len]),
                    _ => decoder.decode(Input::Fec(packet), &mut pcm16[..len]),
                }
                .expect("decode");
            }
        });
        assert_eq!(
            allocations, 0,
            "{:?} {:?} {} ms",
            stream.rate, stream.channels, stream.ms
        );
    }
}

#[test]
fn float_decoding_allocates_nothing() {
    for stream in &STREAMS {
        let packets = encode(stream);
        let mut decoder = Decoder::new(stream.rate, stream.channels).expect("decoder");
        assert_eq!(
            decode_with_losses(&mut decoder, &packets, stream.frame(), stream.channels),
            0,
            "{:?} {:?} {} ms",
            stream.rate,
            stream.channels,
            stream.ms
        );
    }
}

#[cfg(feature = "qext")]
#[test]
fn qext_decoding_allocates_nothing() {
    for rate in [SampleRate::Hz48000, SampleRate::Hz96000] {
        let frame = i32::from(rate) as usize / 50;
        let mut encoder =
            Encoder::new(rate, Channels::Stereo, Application::Audio).expect("encoder");
        encoder.set_qext(Qext::Enabled);
        encoder.set_bitrate(Bitrate::try_from(600_000).expect("valid bitrate"));
        let mut packet = [0u8; 8000];
        let packets: Vec<Vec<u8>> = signal(12, frame, 2)
            .iter()
            .map(|pcm| {
                let len = encoder.encode_float(pcm, &mut packet).expect("encode");
                packet[..len].to_vec()
            })
            .collect();
        let padding = |packet: &[u8]| Packet::parse(packet).expect("valid packet").padding().len();
        assert!(packets.iter().any(|packet| padding(packet) > 0));

        let mut decoder = Decoder::new(rate, Channels::Stereo).expect("decoder");
        assert_eq!(
            decode_with_losses(&mut decoder, &packets, frame, Channels::Stereo),
            0,
            "{rate:?}"
        );
    }
}

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
#[test]
fn neural_concealment_and_enhancement_allocate_their_scratch_once() {
    for stream in &STREAMS[..2] {
        let packets = encode(stream);
        let frame = stream.ms * 48;
        for complexity in [5, 6, 7, 10] {
            let mut decoder = Decoder::new(SampleRate::Hz48000, stream.channels).expect("decoder");
            decoder.set_complexity(Complexity::try_from(complexity).expect("valid complexity"));
            decoder.set_osce_bwe(OsceBwe::Enabled);
            let first = decode_with_losses(&mut decoder, &packets, frame, stream.channels);
            let second = decode_with_losses(&mut decoder, &packets, frame, stream.channels);
            let label = format!("{:?} complexity {complexity}", stream.rate);
            assert!(first <= 2, "{label}: {first} allocations on first use");
            assert_eq!(second, 0, "{label}");
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_parsing_and_decoding_allocate_nothing() {
    let mut encoder =
        Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip).expect("encoder");
    encoder.load_dnn_weights().expect("DRED weights");
    encoder.set_dred_duration(DredDuration::try_from(100).expect("valid duration"));
    encoder.set_packet_loss(PacketLoss::try_from(20).expect("valid loss"));
    encoder.set_bitrate(Bitrate::try_from(32_000).expect("valid bitrate"));
    let mut packet = [0u8; 1500];
    let packets: Vec<Vec<u8>> = signal(40, 320, 1)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();

    let dred_decoder = DredDecoder::new().expect("DRED decoder");
    let mut dred = Dred::new();
    let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono).expect("decoder");
    decoder.set_complexity(Complexity::try_from(10).expect("valid complexity"));
    let mut pcm = [0.0f32; 320];
    let mut pcm16 = [0i16; 320];
    let mut pcm24 = [0i32; 320];
    decoder
        .decode(Input::Packet(&packets[0]), &mut pcm16)
        .expect("decode");
    let mut parsed = 0;
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate().skip(1) {
            let defer = i % 2 == 0;
            let processing = if defer {
                Processing::Deferred
            } else {
                Processing::Now
            };
            let span = dred_decoder
                .parse(packet, 16_000, SampleRate::Hz16000, processing, &mut dred)
                .expect("DRED parse");
            if span.available > 0 {
                parsed += 1;
                if defer {
                    dred_decoder.process(&mut dred).expect("DRED process");
                }
                match parsed % 3 {
                    0 => decoder.decode_dred(&dred, 320, &mut pcm16),
                    1 => decoder.decode_dred24(&dred, 320, &mut pcm24),
                    _ => decoder.decode_dred_float(&dred, 320, &mut pcm),
                }
                .expect("DRED decode");
            }
            decoder
                .decode_float(Input::Packet(packet), &mut pcm)
                .expect("decode");
        }
    });
    assert!(parsed > 0, "no packet carried DRED data");
    assert_eq!(allocations, 0);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_opus_encoding_allocates_nothing() {
    for rate_control in [RateControl::Vbr, RateControl::Cbr] {
        let mut encoder =
            Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip).expect("encoder");
        encoder.load_dnn_weights().expect("DRED weights");
        encoder.set_dred_duration(DredDuration::try_from(100).expect("valid duration"));
        encoder.set_packet_loss(PacketLoss::try_from(20).expect("valid loss"));
        encoder.set_bitrate(Bitrate::try_from(32_000).expect("valid bitrate"));
        encoder.set_rate_control(rate_control);
        let frames = signal(40, 320, 1);
        let mut packet = [0u8; 1500];
        encoder
            .encode_float(&frames[0], &mut packet)
            .expect("encode");
        let allocations = count_allocations(|| {
            for pcm in &frames {
                encoder.encode_float(pcm, &mut packet).expect("encode");
            }
        });
        assert_eq!(allocations, 0, "{rate_control:?}");
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_encoding_allocates_nothing() {
    use opurs::internals::DredEncoder;

    let arch = select_arch();
    let mut encoder = DredEncoder::new();
    encoder.init(48_000, 2);
    assert!(encoder.loaded, "DRED weights");
    let activity = [1u8; 4 * 50];
    let mut buf = [0u8; 1000];
    let frames = signal(20, 960, 2);
    let mut written = 0;
    let allocations = count_allocations(|| {
        for pcm in &frames {
            encoder.compute_latents(pcm, 960, 0, arch);
            written += encoder.encode_payload(&mut buf, 4, 400, 6, 3, 15, &activity, arch);
        }
    });
    assert!(written > 0, "no DRED data was coded");
    assert_eq!(allocations, 0);
}

#[test]
fn multistream_and_projection_decoding_allocate_nothing() {
    let mut encoder = multistream::Encoder::surround(
        SampleRate::Hz48000,
        6,
        MappingFamily::Vorbis,
        Application::Audio,
    )
    .expect("surround encoder");
    let mut decoder =
        multistream::Decoder::new(SampleRate::Hz48000, encoder.layout()).expect("surround decoder");
    let mut packet = [0u8; 8000];
    let packets: Vec<Vec<u8>> = signal(12, 960, 6)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();
    let mut pcm16 = [0i16; 960 * 6];
    let mut pcm24 = [0i32; 960 * 6];
    let mut pcm = [0.0f32; 960 * 6];
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate() {
            match i % 4 {
                0 => decoder.decode(Input::Packet(packet), &mut pcm16),
                1 => decoder.decode24(Input::Packet(packet), &mut pcm24),
                2 => decoder.decode_float(Input::Lost, &mut pcm),
                _ => decoder.decode_float(Input::Packet(packet), &mut pcm),
            }
            .expect("multistream decode");
        }
    });
    assert_eq!(allocations, 0, "multistream");

    let mut encoder = projection::Encoder::new(
        SampleRate::Hz48000,
        9,
        MappingFamily::AmbisonicsProjection,
        Application::Audio,
    )
    .expect("projection encoder");
    let mut decoder = projection::Decoder::new(
        SampleRate::Hz48000,
        encoder.layout(),
        &encoder.demixing_matrix(),
    )
    .expect("projection decoder");
    let packets: Vec<Vec<u8>> = signal(12, 960, 9)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();
    let mut pcm16 = [0i16; 960 * 9];
    let mut pcm24 = [0i32; 960 * 9];
    let mut pcm = [0.0f32; 960 * 9];
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate() {
            match i % 4 {
                0 => decoder.decode(Input::Packet(packet), &mut pcm16),
                1 => decoder.decode24(Input::Packet(packet), &mut pcm24),
                2 => decoder.decode_float(Input::Lost, &mut pcm),
                _ => decoder.decode_float(Input::Packet(packet), &mut pcm),
            }
            .expect("projection decode");
        }
    });
    assert_eq!(allocations, 0, "projection");
}

#[test]
fn custom_coding_allocates_nothing() {
    for channels in [Channels::Mono, Channels::Stereo] {
        let n = i32::from(channels) as usize;
        let mut encoder =
            custom::Encoder::new(SampleRate::Hz48000, channels).expect("custom encoder");
        encoder.set_complexity(Complexity::try_from(10).expect("valid complexity"));
        let mut decoder =
            custom::Decoder::new(SampleRate::Hz48000, channels).expect("custom decoder");
        let frames = signal(16, 960, n);
        let frames16: Vec<Vec<i16>> = frames
            .iter()
            .map(|pcm| pcm.iter().map(|&x| (x * 32_767.0) as i16).collect())
            .collect();
        let mut packet = [0u8; 1275];
        let mut out16 = vec![0i16; 960 * n];
        let mut out24 = vec![0i32; 960 * n];
        let mut out = vec![0.0f32; 960 * n];
        let allocations = count_allocations(|| {
            for (i, (pcm, pcm16)) in frames.iter().zip(&frames16).enumerate() {
                let bytes = 200 + 40 * i;
                let len = match i % 2 {
                    0 => encoder.encode_float(pcm, &mut packet[..bytes]),
                    _ => encoder.encode(pcm16, &mut packet[..bytes]),
                }
                .expect("custom encode");
                let input = if i % 5 == 4 {
                    Input::Lost
                } else {
                    Input::Packet(&packet[..len])
                };
                match i % 3 {
                    0 => decoder.decode(input, &mut out16),
                    1 => decoder.decode24(input, &mut out24),
                    _ => decoder.decode_float(input, &mut out),
                }
                .expect("custom decode");
            }
        });
        assert_eq!(allocations, 0, "{channels:?}");
    }
}
