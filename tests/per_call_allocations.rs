//! Checks that coding calls allocate no heap memory once a codec exists.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
use opurs::OsceBwe;
use opurs::{
    Application, Bitrate, Channels, Complexity, Decoder, Encoder, FrameDuration, InbandFec, Input,
    OpusMSDecoder, OpusMSEncoder, OpusProjectionDecoder, OpusProjectionEncoder, PacketLoss,
    SampleRate, custom,
};
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use opurs::{DredDuration, OpusDRED, OpusDREDDecoder};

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
    encoder.set_expert_frame_duration(Some(stream.duration));
    encoder.set_inband_fec(InbandFec::Enabled);
    encoder.set_packet_loss_perc(PacketLoss::try_from(20).expect("valid loss"));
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
    encoder.set_packet_loss_perc(PacketLoss::try_from(20).expect("valid loss"));
    encoder.set_bitrate(Bitrate::try_from(32_000).expect("valid bitrate"));
    let mut packet = [0u8; 1500];
    let packets: Vec<Vec<u8>> = signal(40, 320, 1)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();

    let mut dred_decoder = OpusDREDDecoder::create().expect("DRED decoder");
    let mut dred = OpusDRED::new();
    let mut processed = OpusDRED::new();
    let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono).expect("decoder");
    decoder.set_complexity(Complexity::try_from(10).expect("valid complexity"));
    let mut pcm = [0.0f32; 320];
    decoder
        .decode_float(Input::Packet(&packets[0]), &mut pcm)
        .expect("decode");
    let mut parsed = 0;
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate().skip(1) {
            let defer = i % 2 == 0;
            let samples = dred_decoder.parse(&mut dred, packet, 16_000, 16_000, None, defer);
            if samples > 0 {
                parsed += 1;
                if defer {
                    assert_eq!(dred_decoder.process(&dred, &mut processed), 0);
                }
                decoder
                    .decode_dred_float(&dred, 320, &mut pcm)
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
fn dred_encoding_allocates_nothing() {
    use opurs::dnn::dred::encoder::{DREDEnc, dred_compute_latents, dred_encode_silk_frame};

    let arch = opurs::arch::opus_select_arch();
    let mut encoder = DREDEnc::new();
    encoder.init(48_000, 2);
    assert!(encoder.loaded, "DRED weights");
    let activity = [1u8; 4 * 50];
    let mut buf = [0u8; 1000];
    let frames = signal(20, 960, 2);
    let mut written = 0;
    let allocations = count_allocations(|| {
        for pcm in &frames {
            dred_compute_latents(&mut encoder, pcm, 960, 0, arch);
            written +=
                dred_encode_silk_frame(&mut encoder, &mut buf, 4, 400, 6, 3, 15, &activity, arch);
        }
    });
    assert!(written > 0, "no DRED data was coded");
    assert_eq!(allocations, 0);
}

#[test]
fn multistream_and_projection_decoding_allocate_nothing() {
    let mut streams = 0;
    let mut coupled = 0;
    let mut mapping = [0u8; 6];
    let mut encoder = OpusMSEncoder::create_surround(
        SampleRate::Hz48000,
        6,
        1,
        &mut streams,
        &mut coupled,
        &mut mapping,
        Application::Audio,
    )
    .expect("surround encoder");
    let mut decoder = OpusMSDecoder::new(SampleRate::Hz48000, 6, streams, coupled, &mapping)
        .expect("surround decoder");
    let mut packet = [0u8; 8000];
    let packets: Vec<Vec<u8>> = signal(12, 960, 6)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, 960, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();
    let mut pcm16 = [0i16; 960 * 6];
    let mut pcm24 = [0i32; 960 * 6];
    let mut pcm = [0.0f32; 960 * 6];
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate() {
            match i % 4 {
                0 => decoder.decode(packet, &mut pcm16, 960, false),
                1 => decoder.decode24(packet, &mut pcm24, 960, false),
                2 => decoder.decode_float(&[], &mut pcm, 960, false),
                _ => decoder.decode_float(packet, &mut pcm, 960, false),
            }
            .expect("multistream decode");
        }
    });
    assert_eq!(allocations, 0, "multistream");

    let mut encoder = OpusProjectionEncoder::new(
        SampleRate::Hz48000,
        9,
        3,
        &mut streams,
        &mut coupled,
        Application::Audio,
    )
    .expect("projection encoder");
    let mut matrix = vec![0u8; encoder.demixing_matrix_size() as usize];
    encoder
        .copy_demixing_matrix(&mut matrix)
        .expect("demixing matrix");
    let mut decoder = OpusProjectionDecoder::new(SampleRate::Hz48000, 9, streams, coupled, &matrix)
        .expect("projection decoder");
    let packets: Vec<Vec<u8>> = signal(12, 960, 9)
        .iter()
        .map(|pcm| {
            let len = encoder.encode_float(pcm, 960, &mut packet).expect("encode");
            packet[..len].to_vec()
        })
        .collect();
    let mut pcm16 = [0i16; 960 * 9];
    let mut pcm24 = [0i32; 960 * 9];
    let mut pcm = [0.0f32; 960 * 9];
    let allocations = count_allocations(|| {
        for (i, packet) in packets.iter().enumerate() {
            match i % 4 {
                0 => decoder.decode(packet, &mut pcm16, 960, false),
                1 => decoder.decode24(packet, &mut pcm24, 960, false),
                2 => decoder.decode_float(&[], &mut pcm, 960, false),
                _ => decoder.decode_float(packet, &mut pcm, 960, false),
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
                let received = if i % 5 == 4 { &[][..] } else { &packet[..len] };
                match i % 3 {
                    0 => decoder.decode(received, &mut out16),
                    1 => decoder.decode24(received, &mut out24),
                    _ => decoder.decode_float(received, &mut out),
                }
                .expect("custom decode");
            }
        });
        assert_eq!(allocations, 0, "{channels:?}");
    }
}
