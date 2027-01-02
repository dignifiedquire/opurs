// In the other configurations, `libopus-sys` builds C without the custom API.
#![cfg(any(not(target_arch = "aarch64"), not(feature = "simd"), feature = "qext"))]

mod test_common;

use std::iter;

#[cfg(feature = "qext")]
use libopus_sys::OPUS_SET_QEXT_REQUEST;
use libopus_sys::{
    OPUS_BITRATE_MAX, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST,
    OPUS_SET_VBR_REQUEST,
};
#[cfg(feature = "qext")]
use opurs::Float;
use opurs::{Bitrate, Channels, SampleRate, custom};
use opurs_tools::parity::{
    self, CCustomEncoder, CustomDecoderOp, CustomDecoderPair, CustomEncoderControl,
    CustomEncoderOp, CustomEncoderPair, Divergence, Pcm, Reference, SampleFormat,
    compare_custom_creation,
};
use proptest::{prelude::*, sample::Index, test_runner::TestCaseError};
#[cfg(feature = "qext")]
use test_common::qext_packet;
use test_common::{
    CONTROL_PROBES, arithmetic_tests,
    signal::{Format, Signal, convert, format, raw_samples, render, signal},
};

// Upstream C: celt/celt.h:CELT_SET_PREDICTION_REQUEST
const CELT_SET_PREDICTION_REQUEST: i32 = 10002;
// Upstream C: celt/celt.h:CELT_SET_CHANNELS_REQUEST
const CELT_SET_CHANNELS_REQUEST: i32 = 10008;
// Upstream C: celt/celt.h:CELT_SET_END_BAND_REQUEST
const CELT_SET_END_BAND_REQUEST: i32 = 10012;
// Upstream C: celt/celt.h:CELT_SET_SIGNALLING_REQUEST
const CELT_SET_SIGNALLING_REQUEST: i32 = 10016;

/// The largest packet the C encoder may write, as `QEXT_PACKET_SIZE_CAP` allows with QEXT.
#[cfg(not(feature = "qext"))]
const MAX_PACKET: u16 = 1275;
#[cfg(feature = "qext")]
const MAX_PACKET: u16 = 3825;

/// The length of a frame, in samples per channel.
#[derive(Clone, Copy, Debug)]
enum FrameLength {
    /// The mode's short MDCT size shifted by the given LM, a size the codec accepts.
    Lm(u8),
    /// A raw sample count, mostly invalid.
    Samples(u16),
}

impl FrameLength {
    fn samples(self, short_mdct_size: i32) -> u16 {
        match self {
            Self::Lm(lm) => u16::try_from(short_mdct_size << lm).expect("at most 1920 samples"),
            Self::Samples(samples) => samples,
        }
    }
}

/// The encoder actions for one frame.
#[derive(Clone, Debug)]
struct EncoderStep {
    before: Vec<CustomEncoderOp>,
    signal: Signal,
    length: FrameLength,
    format: Format,
    /// The bits of samples that replace those of the signal.
    raw: Vec<(Index, u32)>,
    max_bytes: u16,
}

/// A custom encoder and the frames it encodes.
#[derive(Clone, Debug)]
struct EncoderScenario {
    mode: (i32, i32),
    mode_frame: u8,
    channels: Channels,
    signalling: i32,
    steps: Vec<EncoderStep>,
}

/// A run of frames the C reference encoder encodes after `controls`.
#[derive(Clone, Debug)]
struct Segment {
    controls: Vec<(i32, i32)>,
    signal: Signal,
    lm: u8,
    max_bytes: u16,
    frames: usize,
}

/// What happens to a packet on its way to the decoder.
#[derive(Clone, Copy, Debug)]
enum Reception {
    Received,
    Corrupted { at: usize, xor: u8 },
    Truncated { keep: usize },
    Lost,
}

/// The `frame_size` of a decode call.
#[derive(Clone, Copy, Debug)]
enum DecodeLength {
    /// The packet's duration.
    Exact,
    /// A raw sample count.
    Samples(u16),
}

/// The decoder actions for one packet.
#[derive(Clone, Debug)]
struct DecoderStep {
    control: Option<CustomDecoderOp>,
    reception: Reception,
    format: SampleFormat,
    length: DecodeLength,
}

/// A C-encoded stream and a custom decoder fed it through `steps`.
#[derive(Clone, Debug)]
struct DecoderScenario {
    mode: (i32, i32),
    encoder_channels: Channels,
    decoder_channels: Channels,
    signalling: i32,
    segments: Vec<Segment>,
    steps: Vec<DecoderStep>,
}

fn channels() -> impl Strategy<Value = Channels> {
    prop_oneof![Just(Channels::Mono), Just(Channels::Stereo)]
}

fn sample_format() -> impl Strategy<Value = SampleFormat> {
    prop_oneof![
        Just(SampleFormat::I16),
        Just(SampleFormat::I24),
        Just(SampleFormat::F32)
    ]
}

fn encoder_control() -> impl Strategy<Value = CustomEncoderControl> {
    let control = prop_oneof![
        (-1..=11i32).prop_map(CustomEncoderControl::Complexity),
        prop_oneof![
            Just(OPUS_BITRATE_MAX),
            -10..=600i32,
            // Low rates code the high bands in intensity stereo.
            500..=64_000i32,
            500..=1_600_000i32,
        ]
        .prop_map(CustomEncoderControl::Bitrate),
        (-1..=2i32).prop_map(CustomEncoderControl::Vbr),
        (-1..=2i32).prop_map(CustomEncoderControl::VbrConstraint),
        (-1..=101i32).prop_map(CustomEncoderControl::PacketLossPerc),
        (7..=25i32).prop_map(CustomEncoderControl::LsbDepth),
        (-1..=2i32).prop_map(CustomEncoderControl::Signalling),
        (-1..=2i32).prop_map(CustomEncoderControl::PhaseInversionDisabled),
        // Fewer than 21 bands are an error with a header.
        prop_oneof![2 => Just(21), 1 => 12..=22i32].prop_map(CustomEncoderControl::EndBand),
        (-1..=3i32).prop_map(CustomEncoderControl::Prediction),
        (0..=3i32).prop_map(CustomEncoderControl::StreamChannels),
    ];
    #[cfg(feature = "qext")]
    let control = prop_oneof![11 => control, 2 => (-1..=2i32).prop_map(CustomEncoderControl::Qext)];
    control
}

fn encoder_op() -> impl Strategy<Value = CustomEncoderOp> {
    prop_oneof![
        20 => encoder_control().prop_map(CustomEncoderOp::Set),
        1 => Just(CustomEncoderOp::Reset),
    ]
}

fn encoder_step() -> impl Strategy<Value = EncoderStep> {
    (
        prop::collection::vec(encoder_op(), 0..4),
        signal(),
        prop_oneof![
            8 => (0..=3u8).prop_map(FrameLength::Lm),
            1 => (1..=2_100u16).prop_map(FrameLength::Samples),
        ],
        format(),
        raw_samples(),
        prop_oneof![
            4 => Just(1275u16),
            2 => 0..=200u16,
            1 => 200..=2_000u16,
        ],
    )
        .prop_map(
            |(before, signal, length, format, raw, max_bytes)| EncoderStep {
                before,
                signal,
                length,
                format,
                raw,
                max_bytes,
            },
        )
}

/// Returns the static modes as their rate and short MDCT size.
fn modes<A: Reference>() -> Vec<(i32, i32)> {
    let mut modes = vec![(48_000, 120), (96_000, 240)];
    modes.retain(|(rate, _)| A::SAMPLE_RATES.contains(rate));
    modes
}

fn encoder_scenario<A: Reference>() -> impl Strategy<Value = EncoderScenario> {
    (
        prop::sample::select(modes::<A>()),
        0..=3u8,
        channels(),
        0..=1i32,
        prop::collection::vec(encoder_step(), 1..24),
    )
        .prop_map(
            |(mode, mode_frame, channels, signalling, steps)| EncoderScenario {
                mode,
                mode_frame,
                channels,
                signalling,
                steps,
            },
        )
}

/// Returns controls for the C reference encoder.
fn reference_control() -> impl Strategy<Value = (i32, i32)> {
    prop_oneof![
        (0..=10i32).prop_map(|v| (OPUS_SET_COMPLEXITY_REQUEST, v)),
        prop_oneof![
            Just(OPUS_BITRATE_MAX),
            6_000..=64_000i32,
            6_000..=1_000_000i32,
        ]
        .prop_map(|v| (OPUS_SET_BITRATE_REQUEST, v)),
        (0..=1i32).prop_map(|v| (OPUS_SET_VBR_REQUEST, v)),
        (0..=1i32).prop_map(|v| (OPUS_SET_VBR_CONSTRAINT_REQUEST, v)),
        (0..=1i32).prop_map(|v| (CELT_SET_SIGNALLING_REQUEST, v)),
        (13..=21i32).prop_map(|v| (CELT_SET_END_BAND_REQUEST, v)),
        (0..=2i32).prop_map(|v| (CELT_SET_PREDICTION_REQUEST, v)),
        (1..=2i32).prop_map(|v| (CELT_SET_CHANNELS_REQUEST, v)),
        qext_control(),
    ]
}

#[cfg(feature = "qext")]
fn qext_control() -> BoxedStrategy<(i32, i32)> {
    (0..=1i32).prop_map(|v| (OPUS_SET_QEXT_REQUEST, v)).boxed()
}

#[cfg(not(feature = "qext"))]
fn qext_control() -> BoxedStrategy<(i32, i32)> {
    (0..=10i32)
        .prop_map(|v| (OPUS_SET_COMPLEXITY_REQUEST, v))
        .boxed()
}

fn segment() -> impl Strategy<Value = Segment> {
    (
        prop::collection::vec(reference_control(), 0..3),
        signal(),
        0..=3u8,
        prop_oneof![
            3 => Just(MAX_PACKET),
            2 => 3..=1275u16,
        ],
        1..=6usize,
    )
        .prop_map(|(controls, signal, lm, max_bytes, frames)| Segment {
            controls,
            signal,
            lm,
            max_bytes,
            frames,
        })
}

fn reception() -> impl Strategy<Value = Reception> {
    prop_oneof![
        8 => Just(Reception::Received),
        1 => (any::<usize>(), 1..=255u8).prop_map(|(at, xor)| Reception::Corrupted { at, xor }),
        1 => any::<usize>().prop_map(|keep| Reception::Truncated { keep }),
        2 => Just(Reception::Lost),
    ]
}

fn decoder_control() -> impl Strategy<Value = CustomDecoderOp> {
    prop_oneof![
        (-1..=2i32).prop_map(CustomDecoderOp::Signalling),
        (-1..=2i32).prop_map(CustomDecoderOp::PhaseInversionDisabled),
        (12..=22i32).prop_map(CustomDecoderOp::EndBand),
        (0..=3i32).prop_map(CustomDecoderOp::StreamChannels),
        Just(CustomDecoderOp::Reset),
    ]
}

fn decoder_step() -> impl Strategy<Value = DecoderStep> {
    (
        prop::option::weighted(0.1, decoder_control()),
        reception(),
        sample_format(),
        prop_oneof![
            8 => Just(DecodeLength::Exact),
            1 => (1..=2_100u16).prop_map(DecodeLength::Samples),
        ],
    )
        .prop_map(|(control, reception, format, length)| DecoderStep {
            control,
            reception,
            format,
            length,
        })
}

fn decoder_scenario<A: Reference>() -> impl Strategy<Value = DecoderScenario> {
    (
        prop::sample::select(modes::<A>()),
        channels(),
        channels(),
        0..=1i32,
        prop::collection::vec(segment(), 1..=4),
        prop::collection::vec(decoder_step(), 1..32),
    )
        .prop_map(
            |(mode, encoder_channels, decoder_channels, signalling, segments, steps)| {
                DecoderScenario {
                    mode,
                    encoder_channels,
                    decoder_channels,
                    signalling,
                    segments,
                    steps,
                }
            },
        )
}

fn channel_count(channels: Channels) -> usize {
    match channels {
        Channels::Mono => 1,
        Channels::Stereo => 2,
    }
}

fn run_encoder<A: Reference>(
    arithmetic: A,
    scenario: &EncoderScenario,
) -> Result<(), TestCaseError> {
    let (rate, short_mdct_size) = scenario.mode;
    let mut pair = CustomEncoderPair::with_arithmetic(
        arithmetic,
        rate,
        short_mdct_size << scenario.mode_frame,
        scenario.channels,
    )
    .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    let signalling = CustomEncoderControl::Signalling(scenario.signalling);
    pair.apply(&CustomEncoderOp::Set(signalling))
        .map_err(|d| TestCaseError::fail(format!("{signalling:?}: {d:?}")))?;
    let channels = channel_count(scenario.channels);
    let mut t = 0u64;
    let mut index = 0;
    for step in &scenario.steps {
        let length = step.length.samples(short_mdct_size);
        let samples = render(&step.signal, usize::from(length), channels, rate, &mut t);
        let encode = CustomEncoderOp::Encode {
            pcm: convert(samples, step.format, &step.raw),
            max_bytes: step.max_bytes,
        };
        for op in step.before.iter().chain([&encode]) {
            if matches!(op, CustomEncoderOp::Encode { .. }) && pair.is_overflow(step.max_bytes) {
                continue;
            }
            pair.apply(op).map_err(|d| {
                TestCaseError::fail(format!("op {index} {}: {d:?}", format_encoder_op(op)))
            })?;
            index += 1;
        }
    }
    Ok(())
}

/// Encodes the scenario's segments with the C reference encoder.
fn encode(scenario: &DecoderScenario) -> Vec<Vec<u8>> {
    let (rate, short_mdct_size) = scenario.mode;
    let channels = channel_count(scenario.encoder_channels);
    let mut encoder = CCustomEncoder::new(
        rate,
        short_mdct_size,
        i32::try_from(channels).expect("1 or 2"),
    )
    .expect("C accepts every static mode");
    encoder.set(CELT_SET_SIGNALLING_REQUEST, scenario.signalling);
    let mut t = 0u64;
    let mut packets = Vec::new();
    for segment in &scenario.segments {
        for &(request, value) in &segment.controls {
            encoder.set(request, value);
        }
        let frame_size = usize::try_from(short_mdct_size << segment.lm).expect("positive");
        for _ in 0..segment.frames {
            let pcm = Pcm::I16(render(&segment.signal, frame_size, channels, rate, &mut t));
            let mut packet = vec![0u8; usize::from(segment.max_bytes)];
            let ret = encoder.encode_into(&pcm, &mut packet);
            packet.truncate(usize::try_from(ret).unwrap_or(0));
            packets.push(packet);
        }
    }
    packets
}

/// Turns the packets into decoder operations by the scenario's steps.
fn build_decoder_ops(scenario: &DecoderScenario, packets: &[Vec<u8>]) -> Vec<CustomDecoderOp> {
    let (_, short_mdct_size) = scenario.mode;
    let durations: Vec<u16> = scenario
        .segments
        .iter()
        .flat_map(|s| {
            let samples = u16::try_from(short_mdct_size << s.lm).expect("at most 1920");
            iter::repeat_n(samples, s.frames)
        })
        .collect();
    let mut ops = vec![CustomDecoderOp::Signalling(scenario.signalling)];
    for (index, (packet, &duration)) in packets.iter().zip(&durations).enumerate() {
        let step = &scenario.steps[index % scenario.steps.len()];
        if let Some(control) = &step.control {
            ops.push(control.clone());
        }
        let packet = match step.reception {
            Reception::Received => packet.clone(),
            Reception::Corrupted { at, xor } => {
                let mut packet = packet.clone();
                if !packet.is_empty() {
                    let at = at % packet.len();
                    packet[at] ^= xor;
                }
                packet
            }
            Reception::Truncated { keep } => packet[..keep % (packet.len() + 1)].to_vec(),
            Reception::Lost => Vec::new(),
        };
        let frame_size = match step.length {
            DecodeLength::Exact => duration,
            DecodeLength::Samples(samples) => samples,
        };
        ops.push(CustomDecoderOp::Decode {
            packet,
            format: step.format,
            frame_size,
        });
    }
    ops
}

fn run_decoder<A: Reference>(
    arithmetic: A,
    scenario: &DecoderScenario,
) -> Result<(), TestCaseError> {
    let packets = encode(scenario);
    let (rate, short_mdct_size) = scenario.mode;
    let mut pair = CustomDecoderPair::with_arithmetic(
        arithmetic,
        rate,
        short_mdct_size,
        scenario.decoder_channels,
    )
    .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    for (index, op) in build_decoder_ops(scenario, &packets).iter().enumerate() {
        pair.apply(op).map_err(|d| {
            TestCaseError::fail(format!("op {index} {}: {d:?}", format_decoder_op(op)))
        })?;
    }
    Ok(())
}

/// Formats `op` for a failure message, showing a frame's sample count only.
fn format_encoder_op(op: &CustomEncoderOp) -> String {
    match op {
        CustomEncoderOp::Encode { pcm, max_bytes } => {
            format!(
                "Encode {{ samples: {}, max_bytes: {max_bytes} }}",
                pcm.len()
            )
        }
        other => format!("{other:?}"),
    }
}

/// Formats `op` for a failure message, showing a packet's length and first byte only.
fn format_decoder_op(op: &CustomDecoderOp) -> String {
    match op {
        CustomDecoderOp::Decode {
            packet,
            format,
            frame_size,
        } => format!(
            "Decode {{ len: {}, toc: {:?}, {format:?}, frame_size: {frame_size} }}",
            packet.len(),
            packet.first()
        ),
        other => format!("{other:?}"),
    }
}

fn arch_level() -> impl Strategy<Value = i32> {
    prop::sample::select(parity::arch_levels())
}

#[test]
fn custom_cbr_encode_into_two_bytes_matches_max_bitrate() {
    let pcm: Vec<i16> = (0..120)
        .map(|i| if i % 7 == 0 { 3000 } else { 0 })
        .collect();
    let mut cbr = custom::Encoder::new(SampleRate::Hz48000, Channels::Mono).expect("valid encoder");
    cbr.set_bitrate(Bitrate::try_from(6_000).unwrap()).unwrap();
    let mut max = custom::Encoder::new(SampleRate::Hz48000, Channels::Mono).expect("valid encoder");
    let mut cbr_packet = [0u8; 2];
    let mut max_packet = [0u8; 2];
    let cbr_len = cbr.encode(&pcm, &mut cbr_packet).expect("encodes");
    let max_len = max.encode(&pcm, &mut max_packet).expect("encodes");
    assert_eq!((cbr_len, cbr_packet), (max_len, max_packet));
}

fn packets_cut_inside_their_padding_decode_as_in_c<A: Reference>(arithmetic: A) {
    let mut padded = vec![0xFB, 0x41, 255, 2];
    padded.extend((0..20).map(|i| i * 13));
    padded.resize(padded.len() + 256, 0xF8);
    let without_padding_bytes = vec![0xFB, 0x41, 0, 13, 26, 39];
    let mut pair = CustomDecoderPair::with_arithmetic(arithmetic, 48_000, 120, Channels::Stereo)
        .expect("valid decoder");
    for packet in (1..=padded.len())
        .map(|len| padded[..len].to_vec())
        .chain([without_padding_bytes])
    {
        let op = CustomDecoderOp::Decode {
            packet,
            format: SampleFormat::F32,
            frame_size: 960,
        };
        if let Err(divergence) = pair.apply(&op) {
            panic!("{}: {divergence:?}", format_decoder_op(&op));
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn qext_payloads_around_the_largest_size_decode_as_in_c() {
    for len in [11_999, 12_000, 12_001] {
        let mut pair =
            CustomDecoderPair::new(48_000, 960, Channels::Stereo).expect("valid decoder");
        let op = CustomDecoderOp::Decode {
            packet: qext_packet(len),
            format: SampleFormat::F32,
            frame_size: 960,
        };
        if let Err(divergence) = pair.apply(&op) {
            panic!("{len} bytes: {divergence:?}");
        }
    }
}

fn output_above_twice_full_scale_matches_c_in_24_bits<A: Reference>(arithmetic: A) {
    let mut encoder = CCustomEncoder::new(48_000, 960, 1).expect("valid mode");
    let mut decoder = CustomDecoderPair::with_arithmetic(arithmetic, 48_000, 960, Channels::Mono)
        .expect("valid mode");
    let signal = Signal::Square {
        hz: 440,
        amplitude: 32_767,
    };
    let mut t = 0;
    for _ in 0..5 {
        let samples = render(&signal, 960, 1, 48_000, &mut t);
        let mut packet = vec![0; 100];
        let len = encoder.encode_into(&convert(samples, Format::F32(4.0), &[]), &mut packet);
        packet.truncate(usize::try_from(len).expect("encodes"));
        let op = CustomDecoderOp::Decode {
            packet,
            format: SampleFormat::I24,
            frame_size: 960,
        };
        decoder.apply(&op).expect("matches C");
    }
}

fn phase_inversion_of_low_rate_stereo_matches_c<A: Reference>(arithmetic: A) {
    let mut encoder = CustomEncoderPair::with_arithmetic(arithmetic, 48_000, 960, Channels::Stereo)
        .expect("valid mode");
    let mut decoder = CustomDecoderPair::with_arithmetic(arithmetic, 48_000, 960, Channels::Stereo)
        .expect("valid mode");
    let signal = Signal::Noise { amplitude: 10_000 };
    let packets = [0, 1].map(|disabled| {
        let mut reference = CCustomEncoder::new(48_000, 960, 2).expect("valid mode");
        reference.set(OPUS_SET_PHASE_INVERSION_DISABLED_REQUEST, disabled);
        let control = CustomEncoderControl::PhaseInversionDisabled(disabled);
        encoder.apply(&CustomEncoderOp::Reset).expect("matches C");
        encoder
            .apply(&CustomEncoderOp::Set(control))
            .expect("matches C");
        let mut t = 0;
        [(); 10].map(|()| {
            let pcm = Pcm::I16(render(&signal, 960, 2, 48_000, &mut t));
            let mut packet = vec![0; 60];
            assert_eq!(reference.encode_into(&pcm, &mut packet), 60);
            let encode = CustomEncoderOp::Encode { pcm, max_bytes: 60 };
            encoder.apply(&encode).expect("matches C");
            packet
        })
    });
    assert_ne!(packets[0], packets[1]);
    for disabled in [0, 1] {
        let control = CustomDecoderOp::PhaseInversionDisabled(disabled);
        for op in [control, CustomDecoderOp::Reset] {
            decoder.apply(&op).expect("matches C");
        }
        for packet in &packets[0] {
            let op = CustomDecoderOp::Decode {
                packet: packet.clone(),
                format: SampleFormat::F32,
                frame_size: 960,
            };
            decoder.apply(&op).expect("matches C");
        }
    }
}

/// The settings of a stream, changed while it runs.
#[derive(Clone, Copy, Debug)]
struct StreamChange {
    rate: i32,
    max_bytes: u16,
    signalling: i32,
    encoder_channels: Channels,
    decoder_channels: Channels,
    control: CustomEncoderControl,
}

/// Compares both sides before the change, after it, and after a reset that keeps it.
fn compare_stream_change<A: Reference>(arithmetic: A, change: StreamChange) {
    let rate = change.rate;
    let frame_size = rate as usize / 50;
    let channels = channel_count(change.encoder_channels);
    let mut encoder = CustomEncoderPair::with_arithmetic(
        arithmetic,
        rate,
        frame_size as i32,
        change.encoder_channels,
    )
    .expect("valid mode");
    let mut decoder = CustomDecoderPair::with_arithmetic(
        arithmetic,
        rate,
        frame_size as i32,
        change.decoder_channels,
    )
    .expect("valid mode");
    let check = |result: Result<(), Divergence>| {
        if let Err(divergence) = result {
            panic!("{change:?}: {divergence:?}");
        }
    };
    let signalling = CustomEncoderControl::Signalling(change.signalling);
    check(encoder.apply(&CustomEncoderOp::Set(signalling)));
    #[cfg(feature = "qext")]
    check(encoder.apply(&CustomEncoderOp::Set(CustomEncoderControl::Qext(1))));
    check(decoder.apply(&CustomDecoderOp::Signalling(change.signalling)));
    let stream_channels = i32::from(change.encoder_channels);
    check(decoder.apply(&CustomDecoderOp::StreamChannels(stream_channels)));
    let mut t = 0;
    for stage in 0..3 {
        if stage == 1 {
            check(encoder.apply(&CustomEncoderOp::Set(change.control)));
            match change.control {
                CustomEncoderControl::EndBand(v) => {
                    check(decoder.apply(&CustomDecoderOp::EndBand(v)));
                }
                CustomEncoderControl::StreamChannels(v) => {
                    check(decoder.apply(&CustomDecoderOp::StreamChannels(v)));
                }
                _ => {}
            }
        } else if stage == 2 {
            check(encoder.apply(&CustomEncoderOp::Reset));
            check(decoder.apply(&CustomDecoderOp::Reset));
        }
        for frame in 0..4 {
            let signal = if frame % 2 == 0 {
                Signal::Noise { amplitude: 9_000 }
            } else {
                Signal::Square {
                    hz: 300,
                    amplitude: 9_000,
                }
            };
            let pcm = Pcm::I16(render(&signal, frame_size, channels, rate, &mut t));
            let packet = encoder
                .encode(&pcm, change.max_bytes)
                .unwrap_or_else(|divergence| panic!("{change:?}: {divergence:?}"));
            // The packet is empty if opurs rejects the settings, and the decoders conceal a frame.
            check(decoder.apply(&CustomDecoderOp::Decode {
                packet,
                format: SampleFormat::F32,
                frame_size: frame_size as u16,
            }));
        }
    }
}

/// Compares the change with and without header, on decoders of both channel counts.
///
/// Only the large packets have room for QEXT.
fn compare_stream_changes<A: Reference>(
    arithmetic: A,
    channels: Channels,
    control: CustomEncoderControl,
) {
    for (rate, _) in modes::<A>() {
        for (max_bytes, signalling) in [(80, 0), (80, 1), (900, 0), (900, 1)] {
            for decoder_channels in [Channels::Mono, Channels::Stereo] {
                compare_stream_change(
                    arithmetic,
                    StreamChange {
                        rate,
                        max_bytes,
                        signalling,
                        encoder_channels: channels,
                        decoder_channels,
                        control,
                    },
                );
            }
        }
    }
}

fn every_end_band_matches_c<A: Reference>(arithmetic: A) {
    for end_band in 13..=21 {
        for channels in [Channels::Mono, Channels::Stereo] {
            compare_stream_changes(
                arithmetic,
                channels,
                CustomEncoderControl::EndBand(end_band),
            );
        }
    }
}

fn every_prediction_matches_c<A: Reference>(arithmetic: A) {
    for prediction in 0..=2 {
        for channels in [Channels::Mono, Channels::Stereo] {
            compare_stream_changes(
                arithmetic,
                channels,
                CustomEncoderControl::Prediction(prediction),
            );
        }
    }
}

fn every_stream_channel_count_matches_c<A: Reference>(arithmetic: A) {
    for stream_channels in 1..=2 {
        for channels in [Channels::Mono, Channels::Stereo] {
            let control = CustomEncoderControl::StreamChannels(stream_channels);
            compare_stream_changes(arithmetic, channels, control);
        }
    }
}

/// Compares an overdriven 2.5 ms noise frame and a 20 ms sine frame at every arch level.
///
/// The sine's transient analysis depends on the last bit of the mean energy.
fn compare_noise_then_sine<A: Reference>(arithmetic: A, controls: &[CustomEncoderControl]) {
    let frames = [
        (Signal::Noise { amplitude: -9353 }, 3_000u64, 120),
        (
            Signal::Sine {
                hz: 18_532,
                amplitude: 29_443,
            },
            4_432,
            960,
        ),
    ];
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair =
            CustomEncoderPair::with_arithmetic(arithmetic, 48_000, 120, Channels::Stereo)
                .expect("valid encoder");
        let sets = controls
            .iter()
            .map(|&control| CustomEncoderOp::Set(control));
        let encodes = frames.iter().map(|(signal, start, frame_size)| {
            let samples = render(signal, *frame_size, 2, 48_000, &mut start.clone());
            CustomEncoderOp::Encode {
                pcm: convert(samples, Format::F32(4.0), &[]),
                max_bytes: 1275,
            }
        });
        for op in sets.chain(encodes) {
            if let Err(divergence) = pair.apply(&op) {
                let op = format_encoder_op(&op);
                panic!("level {level}, {controls:?}, {op}: {divergence:?}");
            }
        }
    }
}

fn vbr_transient_analysis_matches_c<A: Reference>(arithmetic: A) {
    for constraint in [0, 1] {
        for bitrate in [64_000, 128_000, 256_000] {
            compare_noise_then_sine(
                arithmetic,
                &[
                    CustomEncoderControl::Vbr(1),
                    CustomEncoderControl::VbrConstraint(constraint),
                    CustomEncoderControl::Bitrate(bitrate),
                ],
            );
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn qext_transient_analysis_matches_c() {
    compare_noise_then_sine(Float, &[CustomEncoderControl::Qext(1)]);
}

fn custom_creation_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(
        sample_rate in prop_oneof![
            prop::sample::select(&[8_000, 16_000, 44_100, 48_000, 96_000, 192_000][..]),
            any::<i32>(),
        ],
        frame_size in prop_oneof![
            prop::sample::select(&[60, 120, 240, 480, 960, 1920, 3840][..]),
            -10..=4_100i32,
            any::<i32>(),
        ],
        channels in -1..=3i32,
    )| {
        compare_custom_creation(arithmetic, sample_rate, frame_size, channels)
            .map_err(|d| TestCaseError::fail(format!("{d:?}")))?;
    });
}

fn custom_encoder_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(scenario in encoder_scenario::<A>(), level in arch_level())| {
        parity::set_arch_cap(level);
        run_encoder(arithmetic, &scenario)?;
    });
}

fn custom_decoder_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(scenario in decoder_scenario::<A>(), level in arch_level())| {
        parity::set_arch_cap(level);
        run_decoder(arithmetic, &scenario)?;
    });
}

fn typed_controls_reject_the_values_c_rejects<A: Reference>(arithmetic: A) {
    let mut pair = CustomEncoderPair::with_arithmetic(arithmetic, 48_000, 960, Channels::Stereo)
        .expect("valid encoder");
    let mut decoder = CustomDecoderPair::with_arithmetic(arithmetic, 48_000, 960, Channels::Stereo)
        .expect("valid decoder");
    for &value in CONTROL_PROBES {
        for control in [
            CustomEncoderControl::Complexity(value),
            CustomEncoderControl::Bitrate(value),
            CustomEncoderControl::Vbr(value),
            CustomEncoderControl::VbrConstraint(value),
            CustomEncoderControl::PacketLossPerc(value),
            CustomEncoderControl::LsbDepth(value),
            CustomEncoderControl::PhaseInversionDisabled(value),
            CustomEncoderControl::EndBand(value),
            CustomEncoderControl::Prediction(value),
            CustomEncoderControl::StreamChannels(value),
            #[cfg(feature = "qext")]
            CustomEncoderControl::Qext(value),
        ] {
            if let Err(divergence) = pair.apply(&CustomEncoderOp::Set(control)) {
                panic!("{control:?}: {divergence:?}");
            }
        }
        for op in [
            CustomDecoderOp::PhaseInversionDisabled(value),
            CustomDecoderOp::EndBand(value),
            CustomDecoderOp::StreamChannels(value),
        ] {
            if let Err(divergence) = decoder.apply(&op) {
                panic!("{op:?}: {divergence:?}");
            }
        }
    }
}

arithmetic_tests! {
    packets_cut_inside_their_padding_decode_as_in_c,
    output_above_twice_full_scale_matches_c_in_24_bits,
    phase_inversion_of_low_rate_stereo_matches_c,
    every_end_band_matches_c,
    every_prediction_matches_c,
    every_stream_channel_count_matches_c,
    vbr_transient_analysis_matches_c,
    custom_creation_matches_c,
    custom_encoder_matches_c,
    custom_decoder_matches_c,
    typed_controls_reject_the_values_c_rejects,
}
