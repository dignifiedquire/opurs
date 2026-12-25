// In the other configurations, `libopus-sys` builds C without the custom API.
#![cfg(any(not(target_arch = "aarch64"), not(feature = "simd"), feature = "qext"))]

mod test_common;

use std::iter;

#[cfg(feature = "qext")]
use libopus_sys::OPUS_SET_QEXT_REQUEST;
use libopus_sys::{
    OPUS_BITRATE_MAX, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
};
use opurs::{Bitrate, Channels, SampleRate, custom};
use opurs_tools::parity::{
    self, CCustomEncoder, CustomDecoderOp, CustomDecoderPair, CustomEncoderControl,
    CustomEncoderOp, CustomEncoderPair, Pcm, SampleFormat, compare_custom_creation,
};
use proptest::{prelude::*, test_runner::TestCaseError};
#[cfg(feature = "qext")]
use test_common::qext_packet;
use test_common::{
    CONTROL_PROBES,
    signal::{Signal, render, signal},
};

/// Upstream C: celt/celt.h:CELT_SET_SIGNALLING_REQUEST
const CELT_SET_SIGNALLING_REQUEST: i32 = 10016;

/// The static modes as their rate and short MDCT size.
#[cfg(not(feature = "qext"))]
const MODES: &[(i32, i32)] = &[(48_000, 120)];
#[cfg(feature = "qext")]
const MODES: &[(i32, i32)] = &[(48_000, 120), (96_000, 240)];

/// The largest packet the C encoder may write, as `QEXT_PACKET_SIZE_CAP` allows with QEXT.
#[cfg(not(feature = "qext"))]
const MAX_PACKET: u16 = 1275;
#[cfg(feature = "qext")]
const MAX_PACKET: u16 = 3825;

/// The sample format of an encode call.
#[derive(Clone, Copy, Debug)]
enum Format {
    I16,
    I24,
    /// Floats scaled by the given factor, so factors above 1 overdrive the input.
    F32(f32),
}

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
    max_bytes: u16,
}

/// A custom encoder and the frames it encodes.
#[derive(Clone, Debug)]
struct EncoderScenario {
    mode: (i32, i32),
    mode_frame: u8,
    channels: Channels,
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
    segments: Vec<Segment>,
    steps: Vec<DecoderStep>,
}

fn channels() -> impl Strategy<Value = Channels> {
    prop_oneof![Just(Channels::Mono), Just(Channels::Stereo)]
}

fn format() -> impl Strategy<Value = Format> {
    prop_oneof![
        Just(Format::I16),
        Just(Format::I24),
        prop_oneof![Just(1.0f32), Just(4.0f32)].prop_map(Format::F32),
    ]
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
        prop_oneof![Just(OPUS_BITRATE_MAX), -10..=600i32, 500..=1_600_000i32]
            .prop_map(CustomEncoderControl::Bitrate),
        (-1..=2i32).prop_map(CustomEncoderControl::Vbr),
        (-1..=2i32).prop_map(CustomEncoderControl::VbrConstraint),
        (-1..=101i32).prop_map(CustomEncoderControl::PacketLossPerc),
        (7..=25i32).prop_map(CustomEncoderControl::LsbDepth),
        (-1..=2i32).prop_map(CustomEncoderControl::Signalling),
    ];
    #[cfg(feature = "qext")]
    let control = prop_oneof![7 => control, 2 => (-1..=2i32).prop_map(CustomEncoderControl::Qext)];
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
        // C writes past a 2-byte buffer under a CBR bitrate with signalling.
        prop_oneof![
            4 => Just(1275u16),
            2 => prop_oneof![0..=1u16, 3..=200u16],
            1 => 200..=2_000u16,
        ],
    )
        .prop_map(|(before, signal, length, format, max_bytes)| EncoderStep {
            before,
            signal,
            length,
            format,
            max_bytes,
        })
}

fn encoder_scenario() -> impl Strategy<Value = EncoderScenario> {
    (
        prop::sample::select(MODES),
        0..=3u8,
        channels(),
        prop::collection::vec(encoder_step(), 1..24),
    )
        .prop_map(|(mode, mode_frame, channels, steps)| EncoderScenario {
            mode,
            mode_frame,
            channels,
            steps,
        })
}

/// Returns controls for the C reference encoder.
fn reference_control() -> impl Strategy<Value = (i32, i32)> {
    prop_oneof![
        (0..=10i32).prop_map(|v| (OPUS_SET_COMPLEXITY_REQUEST, v)),
        prop_oneof![Just(OPUS_BITRATE_MAX), 6_000..=1_000_000i32]
            .prop_map(|v| (OPUS_SET_BITRATE_REQUEST, v)),
        (0..=1i32).prop_map(|v| (OPUS_SET_VBR_REQUEST, v)),
        (0..=1i32).prop_map(|v| (OPUS_SET_VBR_CONSTRAINT_REQUEST, v)),
        (0..=1i32).prop_map(|v| (CELT_SET_SIGNALLING_REQUEST, v)),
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

fn decoder_scenario() -> impl Strategy<Value = DecoderScenario> {
    (
        prop::sample::select(MODES),
        channels(),
        channels(),
        prop::collection::vec(segment(), 1..=4),
        prop::collection::vec(decoder_step(), 1..32),
    )
        .prop_map(
            |(mode, encoder_channels, decoder_channels, segments, steps)| DecoderScenario {
                mode,
                encoder_channels,
                decoder_channels,
                segments,
                steps,
            },
        )
}

/// Converts 16-bit samples to `format`.
fn convert(samples: Vec<i16>, format: Format) -> Pcm {
    match format {
        Format::I16 => Pcm::I16(samples),
        Format::I24 => Pcm::I24(samples.into_iter().map(|s| i32::from(s) << 8).collect()),
        Format::F32(scale) => Pcm::F32(
            samples
                .into_iter()
                .map(|s| f32::from(s) / 32768.0 * scale)
                .collect(),
        ),
    }
}

fn channel_count(channels: Channels) -> usize {
    match channels {
        Channels::Mono => 1,
        Channels::Stereo => 2,
    }
}

fn run_encoder(scenario: &EncoderScenario) -> Result<(), TestCaseError> {
    let (rate, short_mdct_size) = scenario.mode;
    let mut pair = CustomEncoderPair::new(
        rate,
        short_mdct_size << scenario.mode_frame,
        scenario.channels,
    )
    .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    let channels = channel_count(scenario.channels);
    let mut t = 0u64;
    let mut index = 0;
    for step in &scenario.steps {
        let length = step.length.samples(short_mdct_size);
        let samples = render(&step.signal, usize::from(length), channels, rate, &mut t);
        let encode = CustomEncoderOp::Encode {
            pcm: convert(samples, step.format),
            max_bytes: step.max_bytes,
        };
        for op in step.before.iter().chain([&encode]) {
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
    let mut ops = Vec::new();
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

fn run_decoder(scenario: &DecoderScenario) -> Result<(), TestCaseError> {
    let packets = encode(scenario);
    let (rate, short_mdct_size) = scenario.mode;
    let mut pair = CustomDecoderPair::new(rate, short_mdct_size, scenario.decoder_channels)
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

#[test]
fn packets_cut_inside_their_padding_decode_as_in_c() {
    let mut padded = vec![0xFB, 0x41, 255, 2];
    padded.extend((0..20).map(|i| i * 13));
    padded.resize(padded.len() + 256, 0xF8);
    let without_padding_bytes = vec![0xFB, 0x41, 0, 13, 26, 39];
    let mut pair = CustomDecoderPair::new(48_000, 120, Channels::Stereo).expect("valid decoder");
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

#[test]
fn output_above_twice_full_scale_matches_c_in_24_bits() {
    let mut encoder = CCustomEncoder::new(48_000, 960, 1).expect("valid mode");
    let mut decoder = CustomDecoderPair::new(48_000, 960, Channels::Mono).expect("valid mode");
    let signal = Signal::Square {
        hz: 440,
        amplitude: 32_767,
    };
    let mut t = 0;
    for _ in 0..5 {
        let samples = render(&signal, 960, 1, 48_000, &mut t);
        let mut packet = vec![0; 100];
        let len = encoder.encode_into(&convert(samples, Format::F32(4.0)), &mut packet);
        packet.truncate(usize::try_from(len).expect("encodes"));
        let op = CustomDecoderOp::Decode {
            packet,
            format: SampleFormat::I24,
            frame_size: 960,
        };
        decoder.apply(&op).expect("matches C");
    }
}

/// Compares an overdriven 2.5 ms noise frame and a 20 ms sine frame at every arch level.
///
/// The sine's transient analysis depends on the last bit of the mean energy.
fn compare_noise_then_sine(controls: &[CustomEncoderControl]) {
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
            CustomEncoderPair::new(48_000, 120, Channels::Stereo).expect("valid encoder");
        let sets = controls
            .iter()
            .map(|&control| CustomEncoderOp::Set(control));
        let encodes = frames.iter().map(|(signal, start, frame_size)| {
            let samples = render(signal, *frame_size, 2, 48_000, &mut start.clone());
            CustomEncoderOp::Encode {
                pcm: convert(samples, Format::F32(4.0)),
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

#[test]
fn vbr_transient_analysis_matches_c() {
    for constraint in [0, 1] {
        for bitrate in [64_000, 128_000, 256_000] {
            compare_noise_then_sine(&[
                CustomEncoderControl::Vbr(1),
                CustomEncoderControl::VbrConstraint(constraint),
                CustomEncoderControl::Bitrate(bitrate),
            ]);
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn qext_transient_analysis_matches_c() {
    compare_noise_then_sine(&[CustomEncoderControl::Qext(1)]);
}

proptest! {
    #[test]
    fn custom_creation_matches_c(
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
    ) {
        compare_custom_creation(sample_rate, frame_size, channels)
            .map_err(|d| TestCaseError::fail(format!("{d:?}")))?;
    }

    #[test]
    fn custom_encoder_matches_c(scenario in encoder_scenario(), level in arch_level()) {
        parity::set_arch_cap(level);
        run_encoder(&scenario)?;
    }

    #[test]
    fn custom_decoder_matches_c(scenario in decoder_scenario(), level in arch_level()) {
        parity::set_arch_cap(level);
        run_decoder(&scenario)?;
    }
}

#[test]
fn typed_controls_reject_the_values_c_rejects() {
    let mut pair = CustomEncoderPair::new(48_000, 960, Channels::Stereo).expect("valid encoder");
    for &value in CONTROL_PROBES {
        for control in [
            CustomEncoderControl::Complexity(value),
            CustomEncoderControl::Bitrate(value),
            CustomEncoderControl::Vbr(value),
            CustomEncoderControl::VbrConstraint(value),
            CustomEncoderControl::PacketLossPerc(value),
            CustomEncoderControl::LsbDepth(value),
            #[cfg(feature = "qext")]
            CustomEncoderControl::Qext(value),
        ] {
            if let Err(divergence) = pair.apply(&CustomEncoderOp::Set(control)) {
                panic!("{control:?}: {divergence:?}");
            }
        }
    }
}
