mod test_common;

use std::ops::Range;
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use std::{iter, sync::mpsc, thread, time::Duration};

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use libopus_sys::OPUS_SET_DRED_DURATION_REQUEST;
#[cfg(feature = "qext")]
use libopus_sys::OPUS_SET_QEXT_REQUEST;
use libopus_sys::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_LOWDELAY, OPUS_APPLICATION_VOIP, OPUS_AUTO,
    OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_NARROWBAND,
    OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_WIDEBAND, OPUS_BITRATE_MAX,
    OPUS_SET_BANDWIDTH_REQUEST, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_DTX_REQUEST, OPUS_SET_FORCE_CHANNELS_REQUEST, OPUS_SET_FORCE_MODE_REQUEST,
    OPUS_SET_INBAND_FEC_REQUEST, OPUS_SET_MAX_BANDWIDTH_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST,
    OPUS_SET_SIGNAL_REQUEST, OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST,
    OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE,
};
use opurs::{Channels, Float, SampleRate, packet::Packet};
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
use opurs::{
    dred::{Dred, DredDecoder, Processing},
    internals::{
        DRED_EXPERIMENTAL_VERSION, DRED_EXTENSION_ID, DredEncoder, ExtensionData, Fill,
        pad_with_extensions, select_arch,
    },
};
#[cfg(feature = "qext")]
use opurs_tools::packet_parts::encode_lacing_length;
use opurs_tools::{
    packet_parts::{Delimiter, FrameCode, PacketParts},
    parity::{self, CEncoder, DecoderOp, DecoderPair, PacketPart, Reference, SampleFormat},
};
use proptest::{prelude::*, test_runner::TestCaseError};
#[cfg(feature = "qext")]
use test_common::qext_packet;
use test_common::{
    CONTROL_PROBES, arithmetic_tests,
    signal::{Signal, render, signal},
};

/// Encoder frame durations, in units of 2.5 ms.
const FRAME_UNITS: &[i32] = &[1, 2, 4, 8, 16, 24, 32, 40, 48];

/// A run of frames sharing a signal and frame duration, after `controls` are applied to the
/// encoder.
#[derive(Clone, Debug)]
struct Segment {
    controls: Vec<(i32, i32)>,
    signal: Signal,
    frame_units: i32,
    frames: usize,
}

#[derive(Clone, Debug)]
struct Stream {
    sample_rate: i32,
    channels: i32,
    application: i32,
    segments: Vec<Segment>,
}

/// The `frame_size` of a decode call: the packet's duration, 120 ms, or a raw value.
#[derive(Clone, Copy, Debug)]
enum FrameSize {
    Exact,
    Max,
    Raw(u16),
}

/// What happens to a packet on its way to the decoder.
#[derive(Clone, Debug)]
enum Reception {
    Received,
    Corrupted {
        at: usize,
        xor: u8,
    },
    Truncated {
        keep: usize,
    },
    Lost,
    LostWithFec,
    /// The packet is lost and concealed from the DRED data of a later packet.
    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    LostWithDred(DredRecovery),
}

/// The recovery of a lost packet from the DRED data `ahead` packets later.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[derive(Clone, Debug)]
struct DredRecovery {
    ahead: usize,
    damage: DredDamage,
    max_dred_samples: DredSamples,
    sampling_rate: SampleRate,
    decode_step: DredDecodeStep,
    offset: DredOffset,
}

/// What happens to the packet carrying the DRED data.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[derive(Clone, Copy, Debug)]
enum DredDamage {
    Intact,
    Corrupted { at: usize, xor: u8 },
    Truncated { keep: usize },
    Emptied,
}

/// The `max_dred_samples` of a DRED parse.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[derive(Clone, Copy, Debug)]
enum DredSamples {
    /// Enough to reach back to the start of the lost packet.
    Needed,
    Raw(usize),
}

/// The step decoding the DRED features of a parse.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[derive(Clone, Copy, Debug)]
enum DredDecodeStep {
    AtParse,
    AtProcess,
    /// The parse defers the decoding and nothing processes it, so the decode fails.
    Never,
}

/// The `dred_offset` of a DRED decode.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[derive(Clone, Copy, Debug)]
enum DredOffset {
    /// The audio between the lost packet and the DRED packet.
    Natural,
    Shifted(isize),
    Raw(usize),
}

/// Whether a scenario may lose packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Network {
    Reliable,
    Lossy,
}

/// The decoder actions for a single packet.
#[derive(Clone, Debug)]
struct Step {
    control: Option<DecoderOp>,
    reception: Reception,
    format: SampleFormat,
    frame_size: FrameSize,
}

/// A stream and a decoder, with `decoder_setup` applied first and `steps` applied to the
/// packets in turn and repeated as needed.
#[derive(Clone, Debug)]
struct Scenario {
    stream: Stream,
    decoder_rate: i32,
    decoder_channels: i32,
    decoder_setup: Vec<DecoderOp>,
    steps: Vec<Step>,
}

fn bandwidth() -> impl Strategy<Value = i32> {
    prop_oneof![
        Just(OPUS_AUTO),
        Just(OPUS_BANDWIDTH_NARROWBAND),
        Just(OPUS_BANDWIDTH_MEDIUMBAND),
        Just(OPUS_BANDWIDTH_WIDEBAND),
        Just(OPUS_BANDWIDTH_SUPERWIDEBAND),
        Just(OPUS_BANDWIDTH_FULLBAND),
    ]
}

fn encoder_control() -> impl Strategy<Value = (i32, i32)> {
    let rate = prop_oneof![
        prop_oneof![Just(OPUS_AUTO), Just(OPUS_BITRATE_MAX), 500..=512_000]
            .prop_map(|v| (OPUS_SET_BITRATE_REQUEST, v)),
        (0..=10).prop_map(|v| (OPUS_SET_COMPLEXITY_REQUEST, v)),
        (0..=1).prop_map(|v| (OPUS_SET_VBR_REQUEST, v)),
        (0..=1).prop_map(|v| (OPUS_SET_VBR_CONSTRAINT_REQUEST, v)),
        (0..=2).prop_map(|v| (OPUS_SET_INBAND_FEC_REQUEST, v)),
        (0..=100).prop_map(|v| (OPUS_SET_PACKET_LOSS_PERC_REQUEST, v)),
        (0..=1).prop_map(|v| (OPUS_SET_DTX_REQUEST, v)),
    ];
    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    let rate = prop_oneof![
        4 => rate,
        1 => (0..=104).prop_map(|v| (OPUS_SET_DRED_DURATION_REQUEST, v)),
    ];
    let shape = prop_oneof![
        bandwidth().prop_map(|v| (OPUS_SET_BANDWIDTH_REQUEST, v)),
        bandwidth().prop_map(|v| (OPUS_SET_MAX_BANDWIDTH_REQUEST, v)),
        prop_oneof![
            Just(OPUS_AUTO),
            Just(OPUS_SIGNAL_VOICE),
            Just(OPUS_SIGNAL_MUSIC)
        ]
        .prop_map(|v| (OPUS_SET_SIGNAL_REQUEST, v)),
        prop_oneof![Just(OPUS_AUTO), Just(1), Just(2)]
            .prop_map(|v| (OPUS_SET_FORCE_CHANNELS_REQUEST, v)),
        prop_oneof![
            Just(OPUS_AUTO),
            Just(MODE_SILK_ONLY),
            Just(MODE_HYBRID),
            Just(MODE_CELT_ONLY)
        ]
        .prop_map(|v| (OPUS_SET_FORCE_MODE_REQUEST, v)),
    ];
    #[cfg(feature = "qext")]
    let shape = prop_oneof![5 => shape, 1 => (0..=1).prop_map(|v| (OPUS_SET_QEXT_REQUEST, v))];
    prop_oneof![rate, shape]
}

fn stream() -> impl Strategy<Value = Stream> {
    let segment = (
        prop::collection::vec(encoder_control(), 0..6),
        signal(),
        prop::sample::select(FRAME_UNITS),
        1..=8usize,
    )
        .prop_map(|(controls, signal, frame_units, frames)| Segment {
            controls,
            signal,
            frame_units,
            frames,
        });
    (
        prop::sample::select(Float::SAMPLE_RATES),
        1..=2i32,
        prop::sample::select(
            &[
                OPUS_APPLICATION_VOIP,
                OPUS_APPLICATION_AUDIO,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            ][..],
        ),
        prop::collection::vec(segment, 1..=4),
        dred_setup(),
        qext_setup(),
    )
        .prop_map(
            |(sample_rate, channels, application, mut segments, mut setup, qext)| {
                setup.extend(qext);
                if let Some(first) = segments.first_mut() {
                    first.controls.splice(0..0, setup);
                }
                Stream {
                    sample_rate,
                    channels,
                    application,
                    segments,
                }
            },
        )
}

/// Returns encoder controls that enable DRED from the first frame in half the streams.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_setup() -> impl Strategy<Value = Vec<(i32, i32)>> {
    prop_oneof![
        Just(Vec::new()),
        (1..=50i32, 1..=104i32).prop_map(|(loss, duration)| vec![
            (OPUS_SET_PACKET_LOSS_PERC_REQUEST, loss),
            (OPUS_SET_DRED_DURATION_REQUEST, duration),
        ]),
    ]
}

#[cfg(not(all(feature = "dred", feature = "builtin-weights")))]
fn dred_setup() -> impl Strategy<Value = Vec<(i32, i32)>> {
    Just(Vec::new())
}

/// Returns encoder controls that enable QEXT from the first frame in a third of the streams.
#[cfg(feature = "qext")]
fn qext_setup() -> impl Strategy<Value = Vec<(i32, i32)>> {
    prop_oneof![
        2 => Just(Vec::new()),
        1 => Just(vec![(OPUS_SET_QEXT_REQUEST, 1)]),
    ]
}

#[cfg(not(feature = "qext"))]
fn qext_setup() -> impl Strategy<Value = Vec<(i32, i32)>> {
    Just(Vec::new())
}

fn decoder_control() -> impl Strategy<Value = DecoderOp> {
    prop_oneof![
        1 => (-40_000..40_000i32).prop_map(DecoderOp::SetGain),
        1 => (-1..=11i32).prop_map(DecoderOp::SetComplexity),
        1 => (-1..=2i32).prop_map(DecoderOp::SetPhaseInversionDisabled),
        1 => (-1..=2i32).prop_map(DecoderOp::SetIgnoreExtensions),
        1 => Just(DecoderOp::Reset),
        osce_bwe_weight() => osce_bwe_control(),
    ]
}

#[cfg(feature = "osce")]
fn osce_bwe_weight() -> u32 {
    1
}

#[cfg(not(feature = "osce"))]
fn osce_bwe_weight() -> u32 {
    0
}

#[cfg(feature = "osce")]
fn osce_bwe_control() -> BoxedStrategy<DecoderOp> {
    (-1..=2i32).prop_map(DecoderOp::SetOsceBwe).boxed()
}

#[cfg(not(feature = "osce"))]
fn osce_bwe_control() -> BoxedStrategy<DecoderOp> {
    Just(DecoderOp::Reset).boxed()
}

/// Decoder controls run before the first packet, and encoder controls added to the first
/// segment, that let the OSCE bandwidth extension run.
#[derive(Clone, Debug, Default)]
struct OsceBweSetup {
    decoder_ops: Vec<DecoderOp>,
    encoder_controls: Vec<(i32, i32)>,
}

/// Returns a setup enabling the OSCE bandwidth extension in a third of the scenarios, two
/// thirds of them with the encoder capped at wideband.
#[cfg(feature = "osce")]
fn osce_bwe_setup() -> impl Strategy<Value = OsceBweSetup> {
    let wideband_cap = prop_oneof![
        2 => Just(vec![(OPUS_SET_MAX_BANDWIDTH_REQUEST, OPUS_BANDWIDTH_WIDEBAND)]),
        1 => Just(Vec::new()),
    ];
    let enabled =
        (4..=10i32, wideband_cap).prop_map(|(complexity, encoder_controls)| OsceBweSetup {
            decoder_ops: vec![
                DecoderOp::SetComplexity(complexity),
                DecoderOp::SetOsceBwe(1),
            ],
            encoder_controls,
        });
    prop_oneof![2 => Just(OsceBweSetup::default()), 1 => enabled]
}

#[cfg(not(feature = "osce"))]
fn osce_bwe_setup() -> impl Strategy<Value = OsceBweSetup> {
    Just(OsceBweSetup::default())
}

fn reception<A: Reference>(network: Network) -> BoxedStrategy<Reception> {
    let received = prop_oneof![
        6 => Just(Reception::Received),
        1 => (any::<usize>(), 1..=255u8).prop_map(|(at, xor)| Reception::Corrupted { at, xor }),
        1 => any::<usize>().prop_map(|keep| Reception::Truncated { keep }),
    ];
    match network {
        Network::Reliable => received.boxed(),
        Network::Lossy => prop_oneof![
            4 => received,
            1 => Just(Reception::Lost),
            1 => Just(Reception::LostWithFec),
            dred_weight::<A>() => dred_recovery(),
        ]
        .boxed(),
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_weight<A: Reference>() -> u32 {
    if A::HAS_DRED { 2 } else { 0 }
}

#[cfg(not(all(feature = "dred", feature = "builtin-weights")))]
fn dred_weight<A: Reference>() -> u32 {
    0
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_recovery() -> BoxedStrategy<Reception> {
    (
        1..=4usize,
        prop_oneof![
            12 => Just(DredDamage::Intact),
            2 => (any::<usize>(), 1..=255u8)
                .prop_map(|(at, xor)| DredDamage::Corrupted { at, xor }),
            1 => any::<usize>().prop_map(|keep| DredDamage::Truncated { keep }),
            1 => Just(DredDamage::Emptied),
        ],
        prop_oneof![
            6 => Just(DredSamples::Needed),
            2 => (0..=200_000usize).prop_map(DredSamples::Raw),
            1 => (0..=i32::MAX as usize).prop_map(DredSamples::Raw),
        ],
        prop_oneof![
            3 => Just(SampleRate::Hz48000),
            1 => prop::sample::select(Float::SAMPLE_RATES)
                .prop_map(|rate| SampleRate::try_from(rate).expect("valid rate")),
        ],
        prop_oneof![
            Just(DredDecodeStep::AtParse),
            Just(DredDecodeStep::AtProcess),
            Just(DredDecodeStep::Never),
        ],
        prop_oneof![
            8 => Just(DredOffset::Natural),
            4 => (-960..=960isize).prop_map(DredOffset::Shifted),
            2 => (0..=200_000usize).prop_map(DredOffset::Raw),
            1 => prop_oneof![Just(0), Just(i32::MAX as usize), 0..=i32::MAX as usize]
                .prop_map(DredOffset::Raw),
        ],
    )
        .prop_map(
            |(ahead, damage, max_dred_samples, sampling_rate, decode_step, offset)| {
                Reception::LostWithDred(DredRecovery {
                    ahead,
                    damage,
                    max_dred_samples,
                    sampling_rate,
                    decode_step,
                    offset,
                })
            },
        )
        .boxed()
}

#[cfg(not(all(feature = "dred", feature = "builtin-weights")))]
fn dred_recovery() -> BoxedStrategy<Reception> {
    Just(Reception::Lost).boxed()
}

fn step<A: Reference>(network: Network) -> impl Strategy<Value = Step> {
    (
        prop::option::weighted(0.1, decoder_control()),
        reception::<A>(network),
        prop_oneof![
            Just(SampleFormat::I16),
            Just(SampleFormat::I24),
            Just(SampleFormat::F32)
        ],
        prop_oneof![
            4 => Just(FrameSize::Exact),
            2 => Just(FrameSize::Max),
            1 => (0..6_000u16).prop_map(FrameSize::Raw),
        ],
    )
        .prop_map(|(control, reception, format, frame_size)| Step {
            control,
            reception,
            format,
            frame_size,
        })
}

fn scenario<A: Reference>(network: Network) -> impl Strategy<Value = Scenario> {
    (
        stream(),
        prop::sample::select(A::SAMPLE_RATES),
        1..=2i32,
        osce_bwe_setup(),
        prop::collection::vec(step::<A>(network), 1..48),
    )
        .prop_map(
            |(mut stream, mut decoder_rate, decoder_channels, setup, steps)| {
                // The extension only runs on SILK decoded at 48 kHz.
                if !setup.decoder_ops.is_empty() {
                    decoder_rate = 48_000;
                }
                if let Some(first) = stream.segments.first_mut() {
                    first.controls.splice(0..0, setup.encoder_controls);
                }
                Scenario {
                    stream,
                    decoder_rate,
                    decoder_channels,
                    decoder_setup: setup.decoder_ops,
                    steps,
                }
            },
        )
}

/// Encodes `stream` with the C encoder and returns its packets.
fn encode(stream: &Stream) -> Vec<Vec<u8>> {
    let mut encoder = CEncoder::new(stream.sample_rate, stream.channels, stream.application)
        .expect("C encoder accepts every generated configuration");
    let channels = stream.channels as usize;
    let mut t = 0u64;
    let mut packets = Vec::new();
    for segment in &stream.segments {
        for &(request, value) in &segment.controls {
            encoder.set(request, value);
        }
        let frame_size = stream.sample_rate / 400 * segment.frame_units;
        for _ in 0..segment.frames {
            let pcm = render(
                &segment.signal,
                frame_size as usize,
                channels,
                stream.sample_rate,
                &mut t,
            );
            packets.push(
                encoder
                    .encode(&pcm, frame_size)
                    .expect("C encoder encodes every generated frame"),
            );
        }
    }
    packets
}

/// Returns the samples per channel `packet` decodes to at `rate` Hz, or `None` if it is invalid.
fn packet_samples(packet: &[u8], rate: i32) -> Option<usize> {
    let rate = SampleRate::try_from(rate).ok()?;
    Packet::parse(packet)
        .ok()
        .map(|parsed| parsed.samples(rate))
}

/// Returns whether `op` runs loss handling: concealment for an empty or one-byte frame, or FEC
/// decoding.
fn runs_loss_handling(op: &DecoderOp) -> bool {
    match op {
        DecoderOp::Decode { packet, part, .. } => {
            *part == PacketPart::Fec
                || packet.is_empty()
                || Packet::parse(packet).is_ok_and(|parsed| parsed.frames().any(|f| f.len() <= 1))
        }
        #[cfg(feature = "dred")]
        DecoderOp::DredParse { .. } | DecoderOp::DredProcess | DecoderOp::DredDecode { .. } => true,
        #[cfg(feature = "osce")]
        DecoderOp::SetOsceBwe(_) => false,
        DecoderOp::SetGain(_)
        | DecoderOp::SetComplexity(_)
        | DecoderOp::SetPhaseInversionDisabled(_)
        | DecoderOp::SetIgnoreExtensions(_)
        | DecoderOp::Reset => false,
    }
}

/// Returns the DRED operations recovering the packet at `index` with `recovery`, or `None`
/// if no packet follows far enough.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_ops(
    recovery: &DredRecovery,
    packets: &[Vec<u8>],
    index: usize,
    rate: i32,
    format: SampleFormat,
    frame_size: u16,
) -> Option<Vec<DecoderOp>> {
    let source = index + recovery.ahead;
    let mut packet = packets.get(source)?.clone();
    match recovery.damage {
        DredDamage::Intact => {}
        DredDamage::Corrupted { at, xor } => {
            if !packet.is_empty() {
                let at = at % packet.len();
                packet[at] ^= xor;
            }
        }
        DredDamage::Truncated { keep } => packet.truncate(keep % (packet.len() + 1)),
        DredDamage::Emptied => packet.clear(),
    }
    let natural: usize = packets[index..source]
        .iter()
        .map(|p| packet_samples(p, rate).unwrap_or(0))
        .sum();
    let max_dred_samples = match recovery.max_dred_samples {
        DredSamples::Needed => {
            let needed = i64::try_from(natural).expect("small") + i64::from(frame_size);
            let samples = needed * i64::from(i32::from(recovery.sampling_rate)) / i64::from(rate);
            samples.clamp(0, i64::from(i32::MAX)) as usize
        }
        DredSamples::Raw(n) => n,
    };
    let processing = match recovery.decode_step {
        DredDecodeStep::AtParse => Processing::Now,
        DredDecodeStep::AtProcess | DredDecodeStep::Never => Processing::Deferred,
    };
    let mut ops = vec![DecoderOp::DredParse {
        packet,
        max_dred_samples,
        sampling_rate: recovery.sampling_rate,
        processing,
    }];
    if let DredDecodeStep::AtProcess = recovery.decode_step {
        ops.push(DecoderOp::DredProcess);
    }
    let dred_offset = match recovery.offset {
        DredOffset::Natural => natural,
        DredOffset::Shifted(shift) => natural.saturating_add_signed(shift),
        DredOffset::Raw(offset) => offset,
    };
    ops.push(DecoderOp::DredDecode {
        dred_offset,
        format,
        frame_size,
    });
    Some(ops)
}

/// Turns `packets` into decoder operations by the scenario's steps, dropping loss handling on a
/// reliable network.
fn build_decoder_ops(scenario: &Scenario, packets: &[Vec<u8>], network: Network) -> Vec<DecoderOp> {
    let rate = scenario.decoder_rate;
    let max = u16::try_from(rate / 1000 * 120).expect("120 ms fits u16");
    let mut ops = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        let step = &scenario.steps[index % scenario.steps.len()];
        if let Some(control) = &step.control {
            ops.push(control.clone());
        }
        let duration = packet_samples(packet, rate).and_then(|n| u16::try_from(n).ok());
        let frame_size = match step.frame_size {
            FrameSize::Exact => duration.unwrap_or(max),
            FrameSize::Max => max,
            FrameSize::Raw(n) => n,
        };
        let (packet, part) = match step.reception {
            Reception::Received => (packet.clone(), PacketPart::Audio),
            Reception::Corrupted { at, xor } => {
                let mut corrupted = packet.clone();
                if !corrupted.is_empty() {
                    let at = at % corrupted.len();
                    corrupted[at] ^= xor;
                }
                (corrupted, PacketPart::Audio)
            }
            Reception::Truncated { keep } => (
                packet[..keep % (packet.len() + 1)].to_vec(),
                PacketPart::Audio,
            ),
            Reception::Lost => (Vec::new(), PacketPart::Audio),
            Reception::LostWithFec => match packets.get(index + 1) {
                Some(next) => (next.clone(), PacketPart::Fec),
                None => (Vec::new(), PacketPart::Audio),
            },
            #[cfg(all(feature = "dred", feature = "builtin-weights"))]
            Reception::LostWithDred(ref recovery) => {
                match dred_ops(recovery, packets, index, rate, step.format, frame_size) {
                    Some(dred) if network == Network::Lossy => {
                        ops.extend(dred);
                        continue;
                    }
                    _ => (Vec::new(), PacketPart::Audio),
                }
            }
        };
        let decode = DecoderOp::Decode {
            packet,
            part,
            format: step.format,
            frame_size,
        };
        if network == Network::Lossy || !runs_loss_handling(&decode) {
            ops.push(decode);
        }
    }
    ops
}

/// Formats `op` for a failure message, showing a packet's length and TOC byte only.
fn format_op(op: &DecoderOp) -> String {
    match op {
        DecoderOp::Decode {
            packet,
            part,
            format,
            frame_size,
        } => format!(
            "Decode {{ len: {}, toc: {:?}, {part:?}, {format:?}, frame_size: {frame_size} }}",
            packet.len(),
            packet.first()
        ),
        #[cfg(all(feature = "dred", feature = "builtin-weights"))]
        DecoderOp::DredParse {
            packet,
            max_dred_samples,
            sampling_rate,
            processing,
        } => format!(
            "DredParse {{ len: {}, toc: {:?}, max_dred_samples: {max_dred_samples}, \
             sampling_rate: {sampling_rate:?}, {processing:?} }}",
            packet.len(),
            packet.first()
        ),
        other => format!("{other:?}"),
    }
}

/// Runs `scenario` through opurs and C and fails on the first divergence.
fn run<A: Reference>(
    arithmetic: A,
    scenario: &Scenario,
    network: Network,
) -> Result<(), TestCaseError> {
    let packets = encode(&scenario.stream);
    let sample_rate = SampleRate::try_from(scenario.decoder_rate).expect("valid rate");
    let channels = Channels::try_from(scenario.decoder_channels).expect("valid channels");
    let mut pair = DecoderPair::with_arithmetic(arithmetic, sample_rate, channels)
        .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    let ops = build_decoder_ops(scenario, &packets, network);
    for (index, op) in scenario.decoder_setup.iter().chain(&ops).enumerate() {
        pair.apply(op)
            .map_err(|d| TestCaseError::fail(format!("op {index} {}: {d:?}", format_op(op))))?;
    }
    Ok(())
}

fn arch_level() -> impl Strategy<Value = i32> {
    prop::sample::select(parity::arch_levels())
}

fn decoder_matches_c_on_received_packets<A: Reference>(arithmetic: A) {
    proptest!(|(
        scenario in scenario::<A>(Network::Reliable),
        level in arch_level(),
    )| {
        parity::set_arch_cap(level);
        run(arithmetic, &scenario, Network::Reliable)?;
    });
}

fn decoder_matches_c_through_packet_loss<A: Reference>(arithmetic: A) {
    proptest!(|(
        scenario in scenario::<A>(Network::Lossy),
        level in arch_level(),
    )| {
        parity::set_arch_cap(level);
        run(arithmetic, &scenario, Network::Lossy)?;
    });
}

fn hybrid_packets_too_short_for_their_redundancy_decode_as_in_c<A: Reference>(arithmetic: A) {
    let redundancy_exceeds_the_packet = [
        0x78, 0x14, 0x01, 0xa7, 0x9c, 0xb8, 0xec, 0xbf, 0x88, 0x0d, 0x3a, 0xfb, 0x82, 0x41, 0xa0,
        0x8b, 0xc3, 0xfd, 0xb0, 0xf6, 0xfe, 0xbb, 0x66, 0xe6,
    ];
    let redundancy_overlaps_the_silk_data = [
        0x78, 0x39, 0xcc, 0xb9, 0x88, 0xe1, 0x18, 0xff, 0x00, 0x05, 0xf9, 0x98, 0x09, 0x05, 0x3f,
        0x43, 0x53, 0x93, 0xfa, 0x0e, 0xc0, 0xfa, 0x15, 0x89, 0xce, 0x32, 0xba, 0x3b, 0x03, 0xdf,
        0x49, 0x03, 0x9b, 0x3d, 0x7e, 0x78, 0x90, 0xd5,
    ];
    for packet in [
        &redundancy_exceeds_the_packet[..],
        &redundancy_overlaps_the_silk_data[..],
    ] {
        let mut pair =
            DecoderPair::with_arithmetic(arithmetic, SampleRate::Hz48000, Channels::Mono)
                .expect("valid decoder");
        for packet in [packet, &[]] {
            let op = DecoderOp::Decode {
                packet: packet.to_vec(),
                part: PacketPart::Audio,
                format: SampleFormat::F32,
                frame_size: 960,
            };
            pair.apply(&op).expect("matches C");
        }
    }
}

/// A signal and the number of frames it lasts.
type Part = (Signal, usize);

/// Returns stereo CELT packets with `parts` one after the other.
fn celt_packets(sample_rate: i32, frame_units: i32, parts: &[Part]) -> Vec<Vec<u8>> {
    encode(&Stream {
        sample_rate,
        channels: 2,
        application: OPUS_APPLICATION_RESTRICTED_LOWDELAY,
        segments: parts
            .iter()
            .map(|(signal, frames)| Segment {
                controls: Vec::new(),
                signal: signal.clone(),
                frame_units,
                frames: *frames,
            })
            .collect(),
    })
}

/// Returns operations that decode `packets` at `sample_rate` and conceal those in `lost`.
fn ops_with_losses(
    packets: &[Vec<u8>],
    sample_rate: SampleRate,
    lost: &[Range<usize>],
) -> Vec<DecoderOp> {
    packets
        .iter()
        .enumerate()
        .map(|(index, packet)| {
            let samples = packet_samples(packet, sample_rate.into()).expect("valid packet");
            let is_lost = lost.iter().any(|range| range.contains(&index));
            DecoderOp::Decode {
                packet: if is_lost { Vec::new() } else { packet.clone() },
                part: PacketPart::Audio,
                format: SampleFormat::F32,
                frame_size: u16::try_from(samples).expect("at most 120 ms"),
            }
        })
        .collect()
}

/// Applies `ops` to a stereo decoder at each SIMD tier and fails on the first difference from C.
fn compare_at_every_tier<A: Reference>(
    arithmetic: A,
    context: &str,
    sample_rate: SampleRate,
    ops: &[DecoderOp],
) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = DecoderPair::with_arithmetic(arithmetic, sample_rate, Channels::Stereo)
            .expect("valid decoder");
        for (index, op) in ops.iter().enumerate() {
            if let Err(divergence) = pair.apply(op) {
                panic!(
                    "{context}, tier {level}, op {index} {}: {divergence:?}",
                    format_op(op)
                );
            }
        }
    }
}

/// Returns signals with pitch periods near both limits of the concealment, 100 and 720 samples at
/// 48 kHz.
fn signals_near_the_pitch_limits(sample_rate: i32) -> Vec<Signal> {
    let scale = u16::try_from(sample_rate / 48_000).expect("1 or 2");
    let mut signals = Vec::new();
    for period in [100, 357, 720] {
        signals.push(Signal::Impulses {
            period: period * scale,
            amplitude: 20_000,
        });
    }
    for hz in [67, 480] {
        signals.push(Signal::Square {
            hz,
            amplitude: 9_000,
        });
        signals.push(Signal::Sine {
            hz,
            amplitude: 9_000,
        });
    }
    signals
}

fn losses_near_the_pitch_limits_match_c<A: Reference>(arithmetic: A) {
    for signal in signals_near_the_pitch_limits(48_000) {
        for frame_units in [1, 2, 4, 8] {
            // The noise takes over after 100 ms.
            let long_loss = 60 / frame_units as usize;
            let frames = 40 / frame_units as usize + 4;
            let packets = celt_packets(
                48_000,
                frame_units,
                &[(signal.clone(), 2 * frames + long_loss)],
            );
            for (first, gap, second) in [(1, 1, 1), (3, 2, 2), (long_loss, 3, 2)] {
                let end = frames + first;
                let lost = [frames..end, end + gap..end + gap + second];
                compare_at_every_tier(
                    arithmetic,
                    &format!("{signal:?}, {frame_units} * 2.5 ms, {lost:?}"),
                    SampleRate::Hz48000,
                    &ops_with_losses(&packets, SampleRate::Hz48000, &lost),
                );
            }
        }
    }
}

fn losses_after_level_changes_match_c<A: Reference>(arithmetic: A) {
    for hz in [70, 150, 300, 480] {
        for (before, after) in [(12_000, 1_500), (1_500, 12_000), (12_000, 7_000)] {
            for frames in 1..10 {
                let [before, after] =
                    [before, after].map(|amplitude| Signal::Square { hz, amplitude });
                let packets = celt_packets(
                    48_000,
                    1,
                    &[(before.clone(), 30), (after.clone(), frames + 10)],
                );
                let lost = 30 + frames..30 + frames + 8;
                compare_at_every_tier(
                    arithmetic,
                    &format!("{before:?} to {after:?}, {lost:?}"),
                    SampleRate::Hz48000,
                    &ops_with_losses(&packets, SampleRate::Hz48000, &[lost]),
                );
            }
        }
    }
}

fn losses_after_a_reset_match_c<A: Reference>(arithmetic: A) {
    let signal = Signal::Square {
        hz: 200,
        amplitude: 9_000,
    };
    let packets = celt_packets(48_000, 4, &[(signal, 24)]);
    let lost = [10..13, 14..17, 20..22];
    let mut ops = ops_with_losses(&packets, SampleRate::Hz48000, &lost);
    for reset in [13, 12, 11, 10] {
        ops.insert(reset, DecoderOp::Reset);
        compare_at_every_tier(
            arithmetic,
            &format!("reset at {reset}"),
            SampleRate::Hz48000,
            &ops,
        );
        ops.remove(reset);
    }
}

#[cfg(feature = "qext")]
#[test]
fn losses_at_96_khz_match_c() {
    for signal in signals_near_the_pitch_limits(96_000) {
        for frame_units in [1, 4, 8] {
            let packets = celt_packets(96_000, frame_units, &[(signal.clone(), 60)]);
            for lost in [[30..31, 33..34], [30..33, 36..40], [30..55, 57..59]] {
                compare_at_every_tier(
                    Float,
                    &format!("{signal:?}, {frame_units} * 2.5 ms, {lost:?}"),
                    SampleRate::Hz96000,
                    &ops_with_losses(&packets, SampleRate::Hz96000, &lost),
                );
            }
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn mode_changes_at_96_khz_match_c() {
    let modes = [
        MODE_SILK_ONLY,
        MODE_CELT_ONLY,
        MODE_HYBRID,
        MODE_CELT_ONLY,
        MODE_SILK_ONLY,
        MODE_HYBRID,
    ];
    const FRAMES: usize = 6;
    let packets = encode(&Stream {
        sample_rate: 48_000,
        channels: 2,
        application: OPUS_APPLICATION_AUDIO,
        segments: modes
            .map(|mode| Segment {
                controls: vec![
                    (OPUS_SET_BITRATE_REQUEST, 64_000),
                    (OPUS_SET_FORCE_MODE_REQUEST, mode),
                ],
                signal: Signal::Square {
                    hz: 200,
                    amplitude: 9_000,
                },
                frame_units: 8,
                frames: FRAMES,
            })
            .to_vec(),
    });
    // The packet before a mode change carries the redundant frame of a clean transition.
    let changes: Vec<_> = (1..modes.len())
        .map(|index| index * FRAMES - 1..index * FRAMES)
        .collect();
    for lost in [&[][..], &changes] {
        compare_at_every_tier(
            Float,
            &format!("{lost:?}"),
            SampleRate::Hz96000,
            &ops_with_losses(&packets, SampleRate::Hz96000, lost),
        );
    }
}

/// Returns operations that conceal `frames` lost packets of 20 ms at 48 kHz.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn lost_frames(frames: usize) -> Vec<DecoderOp> {
    let op = DecoderOp::Decode {
        packet: Vec::new(),
        part: PacketPart::Audio,
        format: SampleFormat::F32,
        frame_size: 960,
    };
    vec![op; frames]
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn changes_of_the_concealment_within_a_loss_match_c() {
    let square = |amplitude| Signal::Square { hz: 150, amplitude };
    let signal = square(9_000);
    // The noise decays no further than to the background energy, which the quiet start lowers.
    let received = ops_with_losses(
        &celt_packets(48_000, 8, &[(square(3), 5), (signal.clone(), 10)]),
        SampleRate::Hz48000,
        &[],
    );
    let packet = dred_encoder_packet(&mut dred_encoder(&signal), 8, 15);
    let [dred, long_dred] = [2, 25].map(|frames| {
        let mut ops = vec![DecoderOp::DredParse {
            packet: packet.clone(),
            max_dred_samples: 48_000,
            sampling_rate: SampleRate::Hz48000,
            processing: Processing::Now,
        }];
        ops.extend((1..=frames).rev().map(|frames| DecoderOp::DredDecode {
            dred_offset: frames * 960,
            format: SampleFormat::F32,
            frame_size: 960,
        }));
        ops
    });
    let neural = [DecoderOp::SetComplexity(5)];
    let no_neural = [DecoderOp::SetComplexity(0)];
    let lost = lost_frames(2);
    // The noise takes over after 100 ms, or after 200 ms of the neural concealment.
    let long_loss = lost_frames(12);
    for (context, steps) in [
        (
            "neural to periodic",
            vec![&neural[..], &lost, &no_neural, &lost],
        ),
        (
            "periodic to neural",
            vec![&no_neural, &lost, &neural, &lost],
        ),
        ("DRED to periodic", vec![&no_neural, &dred, &lost]),
        (
            "periodic to DRED to periodic",
            vec![&no_neural, &lost, &dred, &lost],
        ),
        (
            "noise to DRED to periodic",
            vec![&no_neural, &long_loss, &dred, &lost],
        ),
        (
            "long DRED to periodic to noise",
            vec![&no_neural, &long_dred, &long_loss],
        ),
        (
            "noise to DRED to neural",
            vec![&neural, &long_loss, &dred, &lost],
        ),
    ] {
        let ops: Vec<_> = [&received[..]]
            .into_iter()
            .chain(steps)
            .chain([&received[..]])
            .flatten()
            .cloned()
            .collect();
        compare_at_every_tier(Float, context, SampleRate::Hz48000, &ops);
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_decode_at_extreme_offsets_matches_c() {
    let stream = Stream {
        sample_rate: 48_000,
        channels: 1,
        application: OPUS_APPLICATION_VOIP,
        segments: vec![Segment {
            controls: vec![
                (OPUS_SET_PACKET_LOSS_PERC_REQUEST, 20),
                (OPUS_SET_DRED_DURATION_REQUEST, 100),
            ],
            signal: Signal::Sine {
                hz: 440,
                amplitude: 8000,
            },
            frame_units: 8,
            frames: 20,
        }],
    };
    let packets = encode(&stream);
    let mut pair = DecoderPair::new(SampleRate::Hz48000, Channels::Mono).expect("valid decoder");
    for dred_offset in [0, i32::MAX as usize] {
        for op in [
            DecoderOp::DredParse {
                packet: packets[19].clone(),
                max_dred_samples: 48_000,
                sampling_rate: SampleRate::Hz48000,
                processing: Processing::Now,
            },
            DecoderOp::DredDecode {
                dred_offset,
                format: SampleFormat::F32,
                frame_size: 960,
            },
        ] {
            pair.apply(&op).expect("matches C");
        }
    }
}

/// Returns a packet of one empty 20 ms CELT frame with the DRED `payload`.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_packet(payload: &[u8]) -> Vec<u8> {
    let mut data = vec![b'D', DRED_EXPERIMENTAL_VERSION as u8];
    data.extend(payload);
    let extension = ExtensionData {
        id: DRED_EXTENSION_ID,
        frame: 0,
        data,
    };
    let mut packet = vec![0; 1100];
    packet[0] = 31 << 3;
    let len = pad_with_extensions(&mut packet, 1, 1100, Fill::Extensions, &[extension])
        .expect("valid carrier");
    packet.truncate(len);
    packet
}

/// Returns 400 ms of `signal` at `sample_rate` in packets of 20 ms.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn voice_packets(signal: &Signal, sample_rate: i32) -> Vec<Vec<u8>> {
    encode(&Stream {
        sample_rate,
        channels: 1,
        application: OPUS_APPLICATION_VOIP,
        segments: vec![Segment {
            controls: Vec::new(),
            signal: signal.clone(),
            frame_units: 8,
            frames: 20,
        }],
    })
}

/// Returns a DRED encoder with the latent vectors of 1.2 s of `signal`.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_encoder(signal: &Signal) -> DredEncoder {
    let mut encoder = DredEncoder::new();
    encoder.init(16_000, 1);
    let mut t = 0;
    for _ in 0..60 {
        let pcm = render(signal, 320, 1, 16_000, &mut t);
        let pcm: Vec<_> = pcm.iter().map(|&x| f32::from(x) / 32768.0).collect();
        encoder.compute_latents(&pcm, 320, 0, select_arch());
    }
    encoder
}

/// Returns a packet with the latent vectors of `encoder`, coded with the quantizers from `q0` to
/// `qmax`.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_encoder_packet(encoder: &mut DredEncoder, q0: usize, qmax: usize) -> Vec<u8> {
    let mut payload = [0; 1000];
    let active = [1; 512];
    let len = encoder.encode_payload(&mut payload, 16, 1000, q0, 7, qmax, &active, select_arch());
    dred_packet(&payload[..len])
}

/// Returns an operation that decodes a 20 ms `packet` at 16 kHz.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn decode_20_ms_op(packet: &[u8], format: SampleFormat) -> DecoderOp {
    DecoderOp::Decode {
        packet: packet.to_vec(),
        part: PacketPart::Audio,
        format,
        frame_size: 320,
    }
}

/// Returns operations that conceal all the audio that the DRED data of `packet` covers.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_concealment_ops(packet: Vec<u8>, format: SampleFormat) -> Vec<DecoderOp> {
    let rate = SampleRate::Hz16000;
    let decoder = DredDecoder::new().expect("built-in model");
    let span = decoder
        .parse(&packet, 16_000, rate, Processing::Now, &mut Dred::new())
        .expect("valid payload");
    assert_ne!(span.available, 0);
    let mut ops = vec![DecoderOp::DredParse {
        packet,
        max_dred_samples: 16_000,
        sampling_rate: rate,
        processing: Processing::Now,
    }];
    let frames = span.available / 320;
    ops.extend((1..=frames).rev().map(|frames| DecoderOp::DredDecode {
        dred_offset: frames * 320,
        format,
        frame_size: 320,
    }));
    ops
}

/// Applies `ops` to a mono decoder at 16 kHz and fails on the first difference from C.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn compare_with_c(context: &str, ops: &[DecoderOp]) {
    let mut pair = DecoderPair::new(SampleRate::Hz16000, Channels::Mono).expect("valid decoder");
    for (index, op) in ops.iter().enumerate() {
        if let Err(divergence) = pair.apply(op) {
            panic!("{context}, op {index} {}: {divergence:?}", format_op(op));
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn every_dred_quantizer_limit_decodes_like_c() {
    let signal = Signal::Noise { amplitude: 8000 };
    let packets = voice_packets(&signal, 16_000);
    let mut encoder = dred_encoder(&signal);
    for qmax in 9..=15 {
        let packet = dred_encoder_packet(&mut encoder, 8, qmax);
        let mut ops = vec![DecoderOp::SetComplexity(5)];
        ops.extend(
            packets
                .iter()
                .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
        );
        let concealment = dred_concealment_ops(packet, SampleFormat::F32);
        // With `dq` 7 the quantizer grows by 1 per latent vector, so the eighth one reaches 15.
        // A latent vector covers two frames.
        assert!(concealment.len() > 8 * 2);
        ops.extend(concealment);
        compare_with_c(&format!("qmax {qmax}"), &ops);
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_latents_beyond_the_range_of_the_encoder_decode_like_c() {
    let signal = Signal::Noise { amplitude: 8000 };
    let packets = voice_packets(&signal, 16_000);
    let encoder = dred_encoder(&signal);
    for value in [-2000.0, 2000.0] {
        let mut loud_latent = encoder.clone();
        loud_latent.latents_buffer[0] = value;
        let mut loud_state = encoder.clone();
        loud_state.state_buffer[0] = value;
        for (vector, mut encoder) in [("latent", loud_latent), ("state", loud_state)] {
            let packet = dred_encoder_packet(&mut encoder, 0, 15);
            let mut ops = vec![DecoderOp::SetComplexity(5)];
            ops.extend(
                packets
                    .iter()
                    .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
            );
            ops.extend(dred_concealment_ops(packet, SampleFormat::F32));
            compare_with_c(&format!("{vector} of {value}"), &ops);
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_parse_covers_the_requested_audio_as_c_does() {
    let mut encoder = dred_encoder(&Signal::Noise { amplitude: 8000 });
    let mut pair = DecoderPair::new(SampleRate::Hz16000, Channels::Mono).expect("valid decoder");
    for dred_offset in -40..=16 {
        encoder.dred_offset = dred_offset;
        let packet = dred_encoder_packet(&mut encoder, 8, 15);
        for ms in 0..=100 {
            let op = DecoderOp::DredParse {
                packet: packet.clone(),
                max_dred_samples: ms * 16,
                sampling_rate: SampleRate::Hz16000,
                processing: Processing::Deferred,
            };
            if let Err(divergence) = pair.apply(&op) {
                panic!("offset {dred_offset}, {ms} ms: {divergence:?}");
            }
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn unused_dred_features_do_not_change_a_later_loss() {
    let signal = Signal::Sine {
        hz: 440,
        amplitude: 8000,
    };
    let narrowband = voice_packets(&signal, 8_000);
    let wideband = voice_packets(&signal, 16_000);
    let packet = dred_encoder_packet(&mut dred_encoder(&signal), 8, 15);
    // Below complexity 5 only DRED features select the neural vocoder. Narrowband frames leave
    // them unread.
    let mut ops = vec![DecoderOp::SetComplexity(0)];
    ops.extend(
        narrowband
            .iter()
            .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
    );
    ops.extend(dred_concealment_ops(packet, SampleFormat::F32));
    ops.extend(
        wideband
            .iter()
            .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
    );
    ops.push(decode_20_ms_op(&[], SampleFormat::F32));
    compare_with_c("loss without DRED", &ops);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_concealment_past_the_end_of_the_features_matches_c() {
    let signal = Signal::Sine {
        hz: 440,
        amplitude: 8000,
    };
    let packets = voice_packets(&signal, 16_000);
    let packet = dred_encoder_packet(&mut dred_encoder(&signal), 8, 15);
    // Below complexity 5 only DRED features select the neural vocoder.
    let mut ops = vec![DecoderOp::SetComplexity(0)];
    ops.extend(
        packets
            .iter()
            .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
    );
    ops.push(DecoderOp::DredParse {
        packet,
        max_dred_samples: 16_000,
        sampling_rate: SampleRate::Hz16000,
        processing: Processing::Now,
    });
    ops.push(DecoderOp::DredDecode {
        dred_offset: 320,
        format: SampleFormat::F32,
        frame_size: 960,
    });
    compare_with_c("60 ms from 20 ms of features", &ops);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
const SQUARE_WAVE: Signal = Signal::Square {
    hz: 150,
    amplitude: 9_000,
};

/// Returns 400 ms of [`SQUARE_WAVE`] at 16 kHz in packets of 20 ms, coded with SILK and with CELT.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn silk_and_celt_packets() -> [(&'static str, Vec<Vec<u8>>); 2] {
    [
        ("SILK", MODE_SILK_ONLY, OPUS_APPLICATION_VOIP),
        ("CELT", MODE_CELT_ONLY, OPUS_APPLICATION_AUDIO),
    ]
    .map(|(context, mode, application)| {
        let packets = encode(&Stream {
            sample_rate: 16_000,
            channels: 1,
            application,
            segments: vec![Segment {
                controls: vec![(OPUS_SET_FORCE_MODE_REQUEST, mode)],
                signal: SQUARE_WAVE,
                frame_units: 8,
                frames: 20,
            }],
        });
        (context, packets)
    })
}

/// Returns operations that decode the first `received` of `packets`, and conceal `lost` more.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn run_ops(packets: &[Vec<u8>], received: usize, lost: usize) -> Vec<DecoderOp> {
    packets[..received]
        .iter()
        .map(Vec::as_slice)
        .chain(iter::repeat_n(&[][..], lost))
        .map(|packet| decode_20_ms_op(packet, SampleFormat::F32))
        .collect()
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn a_neural_concealment_after_earlier_losses_matches_c() {
    for (context, packets) in silk_and_celt_packets() {
        // The neural PLC keeps 150 ms of audio.
        for received in [1, 2, 7, 8, 9] {
            for lost in [1, 2, 7, 8, 9] {
                let runs = [(10, 2), (received, lost), (received, 2), (1, 2)];
                let mut ops = vec![DecoderOp::SetComplexity(5)];
                ops.extend(
                    runs.iter()
                        .flat_map(|&(received, lost)| run_ops(&packets, received, lost)),
                );
                compare_with_c(&format!("{context}, {runs:?}"), &ops);
            }
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn a_neural_concealment_after_a_reset_matches_c() {
    for (context, packets) in silk_and_celt_packets() {
        for lost_before in [0, 2] {
            for received in [0, 1, 2, 8] {
                let mut ops = vec![DecoderOp::SetComplexity(5)];
                ops.extend(run_ops(&packets, 10, 2));
                ops.extend(run_ops(&packets, 3, lost_before));
                ops.push(DecoderOp::Reset);
                ops.extend(run_ops(&packets, received, 3));
                ops.extend(run_ops(&packets, 1, 2));
                compare_with_c(
                    &format!("{context}, {lost_before} lost before and {received} received after"),
                    &ops,
                );
            }
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn complexity_changes_within_a_loss_match_c() {
    for (context, packets) in silk_and_celt_packets() {
        for complexities in [[5, 0, 5], [0, 5, 0], [5, 4, 10]] {
            for frames in [1, 2] {
                let mut ops = run_ops(&packets, 10, 0);
                for _ in 0..2 {
                    for complexity in complexities {
                        ops.push(DecoderOp::SetComplexity(complexity));
                        ops.extend(run_ops(&packets, 0, frames));
                    }
                    ops.extend(run_ops(&packets, 2, 0));
                }
                compare_with_c(
                    &format!("{context}, {complexities:?}, {frames} frames"),
                    &ops,
                );
            }
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn changes_between_dred_and_the_neural_concealment_match_c() {
    let packet = dred_encoder_packet(&mut dred_encoder(&SQUARE_WAVE), 8, 15);
    let dred = dred_concealment_ops(packet, SampleFormat::F32);
    let (parse, dred) = dred.split_first().expect("the parse of the packet");
    assert!(dred.len() >= 8);
    for (context, packets) in silk_and_celt_packets() {
        for complexity in [0, 5] {
            let lost = |frames| run_ops(&packets, 0, frames);
            let ops: Vec<_> = [
                vec![DecoderOp::SetComplexity(complexity), parse.clone()],
                run_ops(&packets, 10, 2),
                dred[..2].to_vec(),
                lost(2),
                dred[2..3].to_vec(),
                run_ops(&packets, 1, 0),
                dred[3..5].to_vec(),
                lost(1),
                run_ops(&packets, 9, 0),
                dred[5..7].to_vec(),
                run_ops(&packets, 2, 1),
                dred[7..8].to_vec(),
            ]
            .concat();
            compare_with_c(&format!("{context}, complexity {complexity}"), &ops);
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_output_above_twice_full_scale_matches_c_in_24_bits() {
    let signal = Signal::Noise { amplitude: 30_000 };
    let packets = voice_packets(&signal, 16_000);
    let packet = dred_encoder_packet(&mut dred_encoder(&signal), 8, 15);
    let mut ops = vec![DecoderOp::SetGain(40 << 8)];
    ops.extend(
        packets
            .iter()
            .map(|p| decode_20_ms_op(p, SampleFormat::F32)),
    );
    ops.extend(dred_concealment_ops(packet, SampleFormat::I24));
    compare_with_c("24-bit output", &ops);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn unprocessed_dred_is_rejected_as_in_c() {
    let signal = Signal::Noise { amplitude: 8000 };
    let packets = voice_packets(&signal, 16_000);
    let packet = dred_encoder_packet(&mut dred_encoder(&signal), 8, 15);
    let parse = |packet: &[u8], processing| DecoderOp::DredParse {
        packet: packet.to_vec(),
        max_dred_samples: 16_000,
        sampling_rate: SampleRate::Hz16000,
        processing,
    };
    for format in [SampleFormat::I16, SampleFormat::I24, SampleFormat::F32] {
        let decode = DecoderOp::DredDecode {
            dred_offset: 320,
            format,
            frame_size: 320,
        };
        let ops = [
            decode_20_ms_op(&packets[0], format),
            decode.clone(),
            parse(&packet, Processing::Deferred),
            decode.clone(),
            DecoderOp::DredProcess,
            decode.clone(),
            parse(&packets[1], Processing::Now),
            decode,
            decode_20_ms_op(&[], format),
        ];
        compare_with_c(&format!("{format:?}"), &ops);
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_parse_ends_a_laplace_run_past_the_payload_end_as_c_does() {
    let packet = dred_packet(&[0xFF; 1000]);

    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let result = parity::arch_levels().into_iter().try_for_each(|level| {
            parity::set_arch_cap(level);
            let mut pair = DecoderPair::new(SampleRate::Hz48000, Channels::Mono)?;
            pair.apply(&DecoderOp::DredParse {
                packet: packet.clone(),
                max_dred_samples: 48_000,
                sampling_rate: SampleRate::Hz48000,
                processing: Processing::Now,
            })
        });
        let _ = sender.send(result);
    });
    let result = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("parse finishes");
    result.expect("matches C");
}

fn output_above_twice_full_scale_matches_c_in_24_bits<A: Reference>(arithmetic: A) {
    let packets = encode(&Stream {
        sample_rate: 48_000,
        channels: 2,
        application: OPUS_APPLICATION_AUDIO,
        segments: vec![Segment {
            controls: Vec::new(),
            signal: Signal::Sine {
                hz: 440,
                amplitude: 30_000,
            },
            frame_units: 8,
            frames: 5,
        }],
    });
    let mut pair = DecoderPair::with_arithmetic(arithmetic, SampleRate::Hz48000, Channels::Stereo)
        .expect("valid decoder");
    pair.apply(&DecoderOp::SetGain(20 << 8))
        .expect("valid gain");
    for packet in packets {
        let op = DecoderOp::Decode {
            packet,
            part: PacketPart::Audio,
            format: SampleFormat::I24,
            frame_size: 960,
        };
        pair.apply(&op).expect("matches C");
    }
}

/// The packets of a run.
#[cfg(feature = "osce")]
#[derive(Clone, Copy)]
enum PacketKind {
    /// SILK at 16 kHz, the only packets that OSCE extends.
    WidebandSilk,
    StereoWidebandSilk,
    NarrowbandSilk,
    Hybrid,
    Celt,
}

#[cfg(feature = "osce")]
const VOICE: Signal = Signal::Square {
    hz: 170,
    amplitude: 8000,
};

/// Returns five packets of 20 ms for each of `kinds`, encoded as one stream.
#[cfg(feature = "osce")]
fn encode_runs<const N: usize>(kinds: [PacketKind; N], signal: &Signal) -> [Vec<Vec<u8>>; N] {
    let segments = kinds
        .iter()
        .map(|kind| {
            let (mode, bandwidth, channels) = match kind {
                PacketKind::WidebandSilk => (MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 1),
                PacketKind::StereoWidebandSilk => (MODE_SILK_ONLY, OPUS_BANDWIDTH_WIDEBAND, 2),
                PacketKind::NarrowbandSilk => (MODE_SILK_ONLY, OPUS_BANDWIDTH_NARROWBAND, 1),
                PacketKind::Hybrid => (MODE_HYBRID, OPUS_BANDWIDTH_SUPERWIDEBAND, 1),
                PacketKind::Celt => (MODE_CELT_ONLY, OPUS_BANDWIDTH_FULLBAND, 1),
            };
            Segment {
                controls: vec![
                    (OPUS_SET_BITRATE_REQUEST, 32_000),
                    (OPUS_SET_FORCE_MODE_REQUEST, mode),
                    (OPUS_SET_BANDWIDTH_REQUEST, bandwidth),
                    (OPUS_SET_FORCE_CHANNELS_REQUEST, channels),
                ],
                signal: signal.clone(),
                frame_units: 8,
                frames: 5,
            }
        })
        .collect();
    let packets = encode(&Stream {
        sample_rate: 48_000,
        channels: 2,
        application: OPUS_APPLICATION_VOIP,
        segments,
    });
    let mut packets = packets.into_iter();
    kinds.map(|_| packets.by_ref().take(5).collect())
}

/// Returns an operation that decodes a 20 ms `packet` at 48 kHz, or conceals it if it is empty.
#[cfg(feature = "osce")]
fn decode_fullband_op(packet: &[u8]) -> DecoderOp {
    DecoderOp::Decode {
        packet: packet.to_vec(),
        part: PacketPart::Audio,
        format: SampleFormat::F32,
        frame_size: 960,
    }
}

/// Applies `ops` at every SIMD tier to a stereo decoder at 48 kHz that extends the bandwidth.
#[cfg(feature = "osce")]
fn compare_bandwidth_extension_with_c(context: &str, complexity: i32, ops: &[DecoderOp]) {
    let setup = [
        DecoderOp::SetComplexity(complexity),
        DecoderOp::SetOsceBwe(1),
    ];
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair =
            DecoderPair::new(SampleRate::Hz48000, Channels::Stereo).expect("valid decoder");
        for (index, op) in setup.iter().chain(ops).enumerate() {
            if let Err(divergence) = pair.apply(op) {
                panic!(
                    "{context}, level {level}, op {index} {}: {divergence:?}",
                    format_op(op)
                );
            }
        }
    }
}

#[cfg(feature = "osce")]
#[test]
fn bandwidth_extension_matches_c_across_mode_changes() {
    let runs = encode_runs(
        [
            PacketKind::WidebandSilk,
            PacketKind::Celt,
            PacketKind::WidebandSilk,
            PacketKind::Hybrid,
            PacketKind::WidebandSilk,
            PacketKind::NarrowbandSilk,
            PacketKind::Celt,
        ],
        &VOICE,
    );
    let received: Vec<_> = runs
        .concat()
        .iter()
        .map(|p| decode_fullband_op(p))
        .collect();
    compare_bandwidth_extension_with_c("all received", 10, &received);

    for lost in 0..5 {
        let mut ops = received.clone();
        for op in ops.iter_mut().skip(lost).step_by(5) {
            *op = decode_fullband_op(&[]);
        }
        compare_bandwidth_extension_with_c(&format!("packet {lost} of 5 lost"), 10, &ops);
    }
}

#[cfg(feature = "osce")]
#[test]
fn bandwidth_extension_matches_c_across_complexities() {
    let [silk] = encode_runs([PacketKind::WidebandSilk], &VOICE);
    let mut ops = Vec::new();
    // The extension runs from complexity 4, LACE at 6, and NoLACE from 7.
    for complexity in [3, 4, 6, 7, 3, 10, 5, 0] {
        ops.push(DecoderOp::SetComplexity(complexity));
        ops.extend(silk.iter().map(|p| decode_fullband_op(p)));
        ops.push(decode_fullband_op(&[]));
    }
    compare_bandwidth_extension_with_c("complexity changes", 10, &ops);
}

#[cfg(feature = "osce")]
#[test]
fn reset_ends_the_bandwidth_extension_as_in_c() {
    let [silk, hybrid, celt] = encode_runs(
        [
            PacketKind::WidebandSilk,
            PacketKind::Hybrid,
            PacketKind::Celt,
        ],
        &VOICE,
    );
    for (context, after) in [
        ("SILK after the reset", &silk),
        ("hybrid after the reset", &hybrid),
        ("CELT after the reset", &celt),
    ] {
        let mut ops: Vec<_> = silk.iter().map(|p| decode_fullband_op(p)).collect();
        ops.push(DecoderOp::Reset);
        ops.extend(after.iter().map(|p| decode_fullband_op(p)));
        compare_bandwidth_extension_with_c(context, 10, &ops);
    }
}

#[cfg(feature = "osce")]
#[test]
fn bandwidth_extension_of_a_new_second_channel_matches_c() {
    let runs = encode_runs(
        [
            PacketKind::WidebandSilk,
            PacketKind::StereoWidebandSilk,
            PacketKind::WidebandSilk,
            PacketKind::StereoWidebandSilk,
        ],
        &VOICE,
    );
    let ops: Vec<_> = runs
        .concat()
        .iter()
        .map(|p| decode_fullband_op(p))
        .collect();
    compare_bandwidth_extension_with_c("mono to stereo", 10, &ops);
}

#[cfg(feature = "osce")]
#[test]
fn concealment_continues_the_output_of_osce_as_in_c() {
    // OSCE raises samples of -32768 to -32767 even at complexities without enhancement.
    let loud = Signal::Square {
        hz: 982,
        amplitude: i16::MAX,
    };
    let [silk] = encode_runs([PacketKind::WidebandSilk], &loud);
    // From complexity 5, deep PLC replaces the concealed frame.
    let last = if cfg!(feature = "deep-plc") { 4 } else { 10 };
    for complexity in 0..=last {
        for received in 1..=silk.len() {
            let mut ops: Vec<_> = silk[..received]
                .iter()
                .map(|p| decode_fullband_op(p))
                .collect();
            ops.extend([decode_fullband_op(&[]), decode_fullband_op(&[])]);
            let context = format!("loss after {received} packets, complexity {complexity}");
            compare_bandwidth_extension_with_c(&context, complexity, &ops);
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn stereo_qext_stream_at_96_khz_decodes_at_48_khz_as_in_c() {
    let noise = Signal::Noise {
        amplitude: i16::MAX,
    };
    let setup = vec![
        (OPUS_SET_QEXT_REQUEST, 1),
        (OPUS_SET_BITRATE_REQUEST, 512_000),
    ];
    // The frames of 2.5 and 5 ms code the channels jointly, and most longer ones separately.
    let packets = encode(&Stream {
        sample_rate: 96_000,
        channels: 2,
        application: OPUS_APPLICATION_AUDIO,
        segments: [1, 2, 4, 8]
            .map(|frame_units| Segment {
                controls: setup.clone(),
                signal: noise.clone(),
                frame_units,
                frames: 4,
            })
            .into(),
    });
    // The first frame is only the silence of the encoder's delay.
    for packet in &packets[1..] {
        let padding = Packet::parse(packet).expect("valid packet").padding();
        assert!(!padding.is_empty(), "no QEXT in the packet");
    }
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair =
            DecoderPair::new(SampleRate::Hz48000, Channels::Stereo).expect("valid decoder");
        for packet in &packets {
            let op = DecoderOp::Decode {
                packet: packet.clone(),
                part: PacketPart::Audio,
                format: SampleFormat::F32,
                frame_size: 960,
            };
            pair.apply(&op).expect("matches C");
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn qext_payloads_around_the_largest_size_decode_as_in_c() {
    for len in [11_999, 12_000, 12_001] {
        let mut pair =
            DecoderPair::new(SampleRate::Hz96000, Channels::Stereo).expect("valid decoder");
        let op = DecoderOp::Decode {
            packet: qext_packet(len),
            part: PacketPart::Audio,
            format: SampleFormat::F32,
            frame_size: 1920,
        };
        if let Err(divergence) = pair.apply(&op) {
            panic!("{len} bytes: {divergence:?}");
        }
    }
}

fn typed_complexity_rejects_the_values_c_rejects<A: Reference>(arithmetic: A) {
    let mut pair = DecoderPair::with_arithmetic(arithmetic, SampleRate::Hz48000, Channels::Stereo)
        .expect("valid decoder");
    for &value in CONTROL_PROBES {
        let op = DecoderOp::SetComplexity(value);
        if let Err(divergence) = pair.apply(&op) {
            panic!("{op:?}: {divergence:?}");
        }
    }
}

/// The counters of the concealment stop at 10000 units of 2.5 ms.
fn losses_longer_than_the_counters_of_the_concealment_match_c<A: Reference>(arithmetic: A) {
    for mode in [MODE_CELT_ONLY, MODE_HYBRID] {
        let packets = encode(&Stream {
            sample_rate: 48000,
            channels: 2,
            application: OPUS_APPLICATION_AUDIO,
            segments: vec![Segment {
                controls: vec![(OPUS_SET_FORCE_MODE_REQUEST, mode)],
                signal: Signal::Square {
                    hz: 220,
                    amplitude: 20000,
                },
                frame_units: 8,
                frames: 12,
            }],
        });
        let (before, after) = packets.split_at(8);
        // The shortest frames matter only for CELT, which conceals them one by one.
        let short: &[(u16, usize)] = if mode == MODE_CELT_ONLY {
            &[(1, 10_100)]
        } else {
            &[]
        };
        for &(units, losses) in [(8, 1_300)].iter().chain(short) {
            let decode = |packet: &Vec<u8>, frame_size| DecoderOp::Decode {
                packet: packet.clone(),
                part: PacketPart::Audio,
                format: SampleFormat::F32,
                frame_size,
            };
            let mut ops: Vec<_> = before.iter().map(|packet| decode(packet, 960)).collect();
            ops.resize(ops.len() + losses, decode(&Vec::new(), 120 * units));
            ops.extend(after.iter().map(|packet| decode(packet, 960)));
            let context = format!("mode {mode}, losses of {units} units");
            compare_at_every_tier(arithmetic, &context, SampleRate::Hz48000, &ops);
        }
    }
}

/// Generates the bytes of a frame, with runs of one value in a part of them.
fn arbitrary_frame() -> impl Strategy<Value = Vec<u8>> {
    let byte = || prop_oneof![4 => any::<u8>(), 1 => Just(0u8), 1 => Just(255u8)];
    prop_oneof![
        6 => prop::collection::vec(byte(), 0..=40),
        3 => prop::collection::vec(byte(), 40..=300),
        1 => prop::collection::vec(byte(), 300..=1275),
        1 => (any::<u8>(), 0..=400usize).prop_map(|(value, len)| vec![value; len]),
    ]
}

/// Generates a packet of arbitrary frames with any configuration and frame count code.
fn arbitrary_packet() -> impl Strategy<Value = Vec<u8>> {
    let code = prop_oneof![
        6 => Just(FrameCode::Single),
        1 => Just(FrameCode::EqualPair),
        1 => Just(FrameCode::Pair),
        1 => Just(FrameCode::Equal),
        1 => Just(FrameCode::Varied),
    ];
    let frames = prop::collection::vec(arbitrary_frame(), 1..=4);
    let padding = prop::option::weighted(0.2, prop::collection::vec(any::<u8>(), 0..=40));
    (0..64u8, code, frames, padding).prop_map(|(config, code, frames, padding)| {
        let parts = PacketParts {
            config,
            code,
            frames,
            padding,
        };
        parts.encode(Delimiter::BufferEnd)
    })
}

/// Generates decodes of arbitrary packets, losses and controls for a decoder at `sample_rate`.
///
/// Most packets have one frame of `config`, so that frames of one mode follow each other.
fn arbitrary_ops(sample_rate: i32, config: u8) -> impl Strategy<Value = Vec<DecoderOp>> {
    let packet = prop_oneof![
        4 => arbitrary_packet(),
        6 => arbitrary_frame().prop_map(move |mut frame| {
            frame.insert(0, config << 2);
            frame
        }),
        2 => Just(Vec::new()),
    ];
    let part = prop_oneof![5 => Just(PacketPart::Audio), 1 => Just(PacketPart::Fec)];
    let format = prop_oneof![
        Just(SampleFormat::I16),
        Just(SampleFormat::I24),
        Just(SampleFormat::F32)
    ];
    let unit = u16::try_from(sample_rate / 400).expect("at most 240");
    // The last range has sizes that are no multiple of 2.5 ms.
    let frame_size = prop_oneof![
        6 => Just(48 * unit),
        2 => (1..=48u16).prop_map(move |units| units * unit),
        1 => 1..=48 * unit,
    ];
    let decode =
        (packet, part, format, frame_size).prop_map(|(packet, part, format, frame_size)| {
            DecoderOp::Decode {
                packet,
                part,
                format,
                frame_size,
            }
        });
    let op = prop_oneof![12 => decode, 1 => decoder_control()];
    prop::collection::vec(op, 1..24)
}

/// No encoder writes most of these packets, for example the energies far above full scale.
fn decoder_matches_c_for_arbitrary_packets<A: Reference>(arithmetic: A) {
    proptest!(|(
        (sample_rate, ops) in (prop::sample::select(A::SAMPLE_RATES), 0..64u8)
            .prop_flat_map(|(rate, config)| (Just(rate), arbitrary_ops(rate, config))),
        channels in prop_oneof![Just(Channels::Mono), Just(Channels::Stereo)],
        level in arch_level(),
    )| {
        parity::set_arch_cap(level);
        let sample_rate = SampleRate::try_from(sample_rate).expect("valid rate");
        let mut pair = DecoderPair::with_arithmetic(arithmetic, sample_rate, channels).expect("valid decoder");
        for (index, op) in ops.iter().enumerate() {
            let result = pair.apply(op);
            prop_assert!(result.is_ok(), "op {index} {}: {result:?}", format_op(op));
        }
    });
}

/// Returns a packet of CELT frames with the extensions that give `payloads` to its frames.
///
/// `other` is the payload of another extension before each QEXT payload, if it is not empty.
#[cfg(feature = "qext")]
fn qext_frames_packet(
    config: u8,
    code: FrameCode,
    frames: &[Vec<u8>],
    payloads: &[Option<Vec<u8>>],
    other: &[u8],
) -> Vec<u8> {
    const QEXT_EXTENSION_ID: u8 = 124;
    const OTHER_EXTENSION_ID: u8 = 40;
    let last = payloads.iter().rposition(Option::is_some);
    let mut extensions = Vec::new();
    for (frame, payload) in payloads.iter().enumerate() {
        if frame > 0 {
            // A separator that moves to the next frame.
            extensions.push(0x02);
        }
        let Some(payload) = payload else { continue };
        if let Ok(len @ 1..) = u8::try_from(other.len()) {
            extensions.extend([OTHER_EXTENSION_ID << 1 | 1, len]);
            extensions.extend_from_slice(other);
        }
        // Only the last extension of the packet can end with the padding, without a length.
        if Some(frame) == last && frame + 1 == payloads.len() {
            extensions.push(QEXT_EXTENSION_ID << 1);
        } else {
            extensions.push(QEXT_EXTENSION_ID << 1 | 1);
            encode_lacing_length(payload.len(), 255, &mut extensions);
        }
        extensions.extend_from_slice(payload);
    }
    let parts = PacketParts {
        config,
        code,
        frames: frames.to_vec(),
        padding: Some(extensions),
    };
    parts.encode(Delimiter::BufferEnd)
}

#[cfg(feature = "qext")]
proptest! {
    #[test]
    fn qext_payloads_of_any_frame_decode_like_c(
        frames in prop::collection::vec(prop::collection::vec(any::<u8>(), 20..=200), 2..=6),
        payloads in prop::collection::vec(
            prop::option::weighted(0.6, prop::collection::vec(any::<u8>(), 0..=600)),
            6,
        ),
        other in prop::collection::vec(any::<u8>(), 0..=3),
        lm in 0..=3u8,
        is_stereo in any::<bool>(),
        code in prop_oneof![Just(FrameCode::Equal), Just(FrameCode::Varied)],
        sample_rate in prop_oneof![Just(SampleRate::Hz48000), Just(SampleRate::Hz96000)],
        level in arch_level(),
    ) {
        parity::set_arch_cap(level);
        let config = (28 + lm) << 1 | u8::from(is_stereo);
        let payloads = &payloads[..frames.len()];
        let packet = qext_frames_packet(config, code, &frames, payloads, &other);
        let channels = if is_stereo { Channels::Stereo } else { Channels::Mono };
        let mut pair = DecoderPair::new(sample_rate, channels).expect("valid decoder");
        let op = DecoderOp::Decode {
            packet,
            part: PacketPart::Audio,
            format: SampleFormat::F32,
            frame_size: u16::try_from(i32::from(sample_rate) * 3 / 25).expect("120 ms"),
        };
        for round in 0..2 {
            let result = pair.apply(&op);
            prop_assert!(result.is_ok(), "round {round}: {result:?}");
        }
    }
}

/// The decoder reads a QEXT payload of a frame after one without a payload.
#[cfg(feature = "qext")]
#[test]
fn qext_payload_of_a_later_frame_changes_its_audio() {
    use opurs::{Decoder, Extensions, Input};
    use rand_core::Rng;
    use test_common::TestRng;

    let mut rng = TestRng::from_iseed(7);
    let mut random_bytes = |len| -> Vec<u8> { (0..len).map(|_| rng.next_u32() as u8).collect() };
    let frames = [random_bytes(120), random_bytes(120), random_bytes(120)];
    let payloads = [None, Some(random_bytes(300)), Some(random_bytes(50))];
    let packet = qext_frames_packet(31 << 1 | 1, FrameCode::Equal, &frames, &payloads, &[]);
    let decode = |extensions| {
        let mut decoder = Decoder::new(SampleRate::Hz48000, Channels::Stereo).expect("valid");
        decoder.set_extensions(extensions);
        let mut pcm = vec![0f32; 2 * 2880];
        let samples = decoder.decode_float(Input::Packet(&packet), &mut pcm);
        assert_eq!(samples, Ok(2880));
        pcm
    };
    let with_payloads = decode(Extensions::Enabled);
    let without = decode(Extensions::Disabled);
    let frame = |pcm: &[f32], index: usize| pcm[index * 1920..(index + 1) * 1920].to_vec();
    assert_eq!(frame(&with_payloads, 0), frame(&without, 0));
    assert_ne!(frame(&with_payloads, 1), frame(&without, 1));
    assert_ne!(frame(&with_payloads, 2), frame(&without, 2));
}

arithmetic_tests! {
    decoder_matches_c_on_received_packets,
    decoder_matches_c_through_packet_loss,
    hybrid_packets_too_short_for_their_redundancy_decode_as_in_c,
    losses_near_the_pitch_limits_match_c,
    losses_after_level_changes_match_c,
    losses_after_a_reset_match_c,
    output_above_twice_full_scale_matches_c_in_24_bits,
    typed_complexity_rejects_the_values_c_rejects,
    losses_longer_than_the_counters_of_the_concealment_match_c,
    decoder_matches_c_for_arbitrary_packets,
}
