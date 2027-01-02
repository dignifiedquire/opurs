mod test_common;

use libopus_sys::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_CELT, OPUS_APPLICATION_RESTRICTED_LOWDELAY,
    OPUS_APPLICATION_RESTRICTED_SILK, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BANDWIDTH_FULLBAND,
    OPUS_BANDWIDTH_NARROWBAND, OPUS_BANDWIDTH_WIDEBAND, OPUS_BITRATE_MAX, OPUS_FRAMESIZE_120_MS,
    OPUS_FRAMESIZE_ARG, OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE,
};
use opurs::{Application, Float, SampleRate};
use opurs_tools::parity::{
    self, CMultistreamEncoder, ChannelMap, DecoderOp, EncoderControl, EncoderLayout, EncoderOp,
    MultistreamDecoderPair, MultistreamEncoderPair, PacketPart, Pcm, Reference, SampleFormat,
    StreamLayout,
};
use proptest::{prelude::*, sample::Index, test_runner::TestCaseError};
use test_common::{
    CONTROL_PROBES, arithmetic_tests, encoder_controls,
    signal::{Format, Signal, convert, format, raw_samples, render, repeats, signal},
};

/// Encoder frame durations, in units of 2.5 ms.
const FRAME_UNITS: &[usize] = &[1, 2, 4, 8, 16, 24, 32, 40, 48];
const APPLICATIONS: &[i32] = &[
    OPUS_APPLICATION_VOIP,
    OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_LOWDELAY,
    OPUS_APPLICATION_RESTRICTED_SILK,
    OPUS_APPLICATION_RESTRICTED_CELT,
];
/// Ambisonics channel counts of orders 0 to 3, with and without two non-diegetic channels.
const AMBISONICS_CHANNELS: &[i32] = &[1, 3, 4, 6, 9, 11, 16, 18];
/// Bytes of the largest output buffer.
const MAX_PACKET: u16 = 20_000;

#[derive(Clone, Debug)]
enum EncoderStep {
    Control(EncoderControl),
    Encode {
        signal: Signal,
        frame_units: usize,
        format: Format,
        /// The bits of samples that replace those of the signal.
        raw: Vec<(Index, u32)>,
        max_bytes: u16,
        /// How often the encoder codes the frame.
        repeats: usize,
    },
    Reset,
}

#[derive(Clone, Debug)]
struct EncoderScenario {
    sample_rate: i32,
    layout: EncoderLayout,
    application: i32,
    steps: Vec<EncoderStep>,
}

/// A run of frames sharing a signal and frame duration, after `controls` are applied.
#[derive(Clone, Debug)]
struct Segment {
    controls: Vec<EncoderControl>,
    signal: Signal,
    frame_units: usize,
    frames: usize,
}

#[derive(Clone, Debug)]
struct Stream {
    sample_rate: i32,
    layout: EncoderLayout,
    application: i32,
    segments: Vec<Segment>,
}

/// The `frame_size` of a decode call: the packet's duration, 120 ms, or a raw value.
#[derive(Clone, Copy, Debug)]
enum DecodeSize {
    Exact,
    Max,
    Raw(u16),
}

/// What happens to a packet on its way to the decoder.
#[derive(Clone, Debug)]
enum Reception {
    Received,
    Corrupted { at: usize, xor: u8 },
    Truncated { keep: usize },
    Lost,
    LostWithFec,
}

#[derive(Clone, Debug)]
struct DecoderStep {
    control: Option<DecoderOp>,
    reception: Reception,
    format: SampleFormat,
    size: DecodeSize,
}

#[derive(Clone, Debug)]
struct DecoderScenario {
    stream: Stream,
    decoder_rate: i32,
    steps: Vec<DecoderStep>,
}

/// Output channels of a decoder, for the streams of any encoder.
#[derive(Clone, Debug)]
enum OutputLayout {
    /// The decoded channel for each output channel, or `None` for silence.
    Table(Vec<Option<Index>>),
    /// At most one output channel per decoded channel, demixed with `coefficients` in turn.
    Demixing {
        channels: Index,
        coefficients: Vec<i16>,
    },
}

impl OutputLayout {
    /// Returns the layout decoding the streams of `encoded` to these channels.
    fn stream_layout(&self, encoded: &StreamLayout) -> StreamLayout {
        let decoded = usize::try_from(encoded.streams + encoded.coupled_streams)
            .expect("positive channel count");
        let (channels, mapping) = match self {
            Self::Table(entries) => {
                let mapping = entries.iter().map(|entry| {
                    entry.map_or(255, |index| {
                        u8::try_from(index.index(decoded)).expect("at most 255 decoded channels")
                    })
                });
                (entries.len(), ChannelMap::Table(mapping.collect()))
            }
            Self::Demixing {
                channels,
                coefficients,
            } => {
                let channels = channels.index(decoded) + 1;
                let matrix = coefficients
                    .iter()
                    .cycle()
                    .take(channels * decoded)
                    .flat_map(|coefficient| coefficient.to_le_bytes())
                    .collect();
                (channels, ChannelMap::Demixing { matrix, gain: 0 })
            }
        };
        StreamLayout {
            channels: i32::try_from(channels).expect("few channels"),
            streams: encoded.streams,
            coupled_streams: encoded.coupled_streams,
            mapping,
        }
    }
}

fn explicit_layout() -> impl Strategy<Value = EncoderLayout> {
    (1..=4i32, 0..=4i32, 1..=8i32)
        .prop_flat_map(|(streams, coupled, channels)| {
            let coupled_streams = coupled.min(streams);
            let decoded = u8::try_from(streams + coupled_streams).unwrap_or(u8::MAX);
            let entry = prop_oneof![8 => 0..decoded, 1 => Just(255u8)];
            let mapping = prop::collection::vec(entry, usize::try_from(channels).unwrap_or(1));
            (Just((streams, coupled_streams, channels)), mapping)
        })
        .prop_map(
            |((streams, coupled_streams, channels), mapping)| EncoderLayout::Explicit {
                channels,
                streams,
                coupled_streams,
                mapping,
            },
        )
}

fn layout() -> impl Strategy<Value = EncoderLayout> {
    let surround = |channels: BoxedStrategy<i32>, mapping_family: i32| {
        channels.prop_map(move |channels| EncoderLayout::Surround {
            channels,
            mapping_family,
        })
    };
    prop_oneof![
        1 => surround((1..=2i32).boxed(), 0),
        3 => surround((1..=8i32).boxed(), 1),
        2 => surround(prop::sample::select(AMBISONICS_CHANNELS).boxed(), 2),
        1 => surround((1..=8i32).boxed(), 255),
        2 => prop::sample::select(AMBISONICS_CHANNELS)
            .prop_map(|channels| EncoderLayout::Projection { channels }),
        2 => explicit_layout(),
        1 => (0..=12i32, -1..=4i32).prop_map(|(channels, mapping_family)| EncoderLayout::Surround {
            channels,
            mapping_family,
        }),
    ]
}

fn encoder_control() -> impl Strategy<Value = EncoderControl> {
    let bandwidth = prop_oneof![
        Just(OPUS_AUTO),
        Just(OPUS_BANDWIDTH_NARROWBAND),
        Just(OPUS_BANDWIDTH_WIDEBAND),
        Just(OPUS_BANDWIDTH_FULLBAND),
        Just(0),
    ];
    let control = prop_oneof![
        4 => prop_oneof![
            Just(OPUS_AUTO),
            Just(OPUS_BITRATE_MAX),
            -10..=0i32,
            // C raises these to 500 for each channel.
            1..=499i32,
            500..=2_000_000i32,
            1..=i32::MAX
        ]
        .prop_map(EncoderControl::Bitrate),
        2 => (-1..=11i32).prop_map(EncoderControl::Complexity),
        1 => (-1..=2i32).prop_map(EncoderControl::Vbr),
        1 => (-1..=2i32).prop_map(EncoderControl::VbrConstraint),
        1 => bandwidth.clone().prop_map(EncoderControl::Bandwidth),
        1 => bandwidth.prop_map(EncoderControl::MaxBandwidth),
        1 => prop_oneof![Just(OPUS_AUTO), Just(OPUS_SIGNAL_VOICE), Just(OPUS_SIGNAL_MUSIC), Just(0)]
            .prop_map(EncoderControl::Signal),
        1 => prop::sample::select(APPLICATIONS).prop_map(EncoderControl::Application),
        1 => (-1..=3i32).prop_map(EncoderControl::InbandFec),
        1 => (-1..=101i32).prop_map(EncoderControl::PacketLossPerc),
        1 => (-1..=2i32).prop_map(EncoderControl::Dtx),
        1 => (7..=25i32).prop_map(EncoderControl::LsbDepth),
        // C stores any duration and fails at the next encode, while opurs rejects an invalid
        // one when it is set, so only valid durations are compared.
        1 => (OPUS_FRAMESIZE_ARG..=OPUS_FRAMESIZE_120_MS).prop_map(EncoderControl::ExpertFrameDuration),
        1 => (-1..=2i32).prop_map(EncoderControl::PredictionDisabled),
        1 => (-1..=2i32).prop_map(EncoderControl::PhaseInversionDisabled),
        1 => prop_oneof![Just(OPUS_AUTO), Just(1), Just(2), Just(3)]
            .prop_map(EncoderControl::ForceChannels),
        1 => prop_oneof![
            Just(OPUS_AUTO),
            Just(MODE_SILK_ONLY),
            Just(MODE_HYBRID),
            Just(MODE_CELT_ONLY)
        ]
        .prop_map(EncoderControl::ForceMode),
    ];
    #[cfg(feature = "qext")]
    let control = prop_oneof![20 => control, 1 => (-1..=2i32).prop_map(EncoderControl::Qext)];
    control
}

fn encoder_step() -> impl Strategy<Value = EncoderStep> {
    prop_oneof![
        2 => encoder_control().prop_map(EncoderStep::Control),
        6 => (
            signal(),
            prop::sample::select(FRAME_UNITS),
            format(),
            raw_samples(),
            prop_oneof![6 => Just(MAX_PACKET), 2 => 0u16..=600, 1 => 601..MAX_PACKET],
            repeats(),
        )
            .prop_map(
                |(signal, frame_units, format, raw, max_bytes, repeats)| EncoderStep::Encode {
                    signal,
                    frame_units,
                    format,
                    raw,
                    max_bytes,
                    repeats,
                },
            ),
        1 => Just(EncoderStep::Reset),
    ]
}

fn encoder_scenario<A: Reference>() -> impl Strategy<Value = EncoderScenario> {
    (
        prop::sample::select(A::SAMPLE_RATES),
        layout(),
        prop::sample::select(APPLICATIONS),
        prop::collection::vec(encoder_step(), 1..16),
        dtx_setup(),
    )
        .prop_map(|(sample_rate, layout, application, mut steps, dtx)| {
            steps.splice(0..0, dtx);
            EncoderScenario {
                sample_rate,
                layout,
                application,
                steps,
            }
        })
}

/// Returns a scenario in which only the last stream codes the first frame, because CBR gives it the
/// bytes that the others leave. It then rejects a new application, which the others accept.
fn rejected_application<A: Reference>() -> impl Strategy<Value = EncoderScenario> {
    // The other applications reject every change.
    let application = || prop::sample::select(&APPLICATIONS[..3]);
    (
        prop::sample::select(A::SAMPLE_RATES),
        2..=8i32,
        application(),
        1400..2400i32,
        signal(),
        application(),
        prop::collection::vec(encoder_step(), 0..4),
    )
        .prop_map(
            |(sample_rate, channels, application, rate, signal, new_application, steps)| {
                let start = [
                    EncoderStep::Control(EncoderControl::Bitrate(rate * channels)),
                    EncoderStep::Control(EncoderControl::Vbr(0)),
                    EncoderStep::Encode {
                        signal,
                        frame_units: 16,
                        format: Format::I16,
                        raw: Vec::new(),
                        max_bytes: MAX_PACKET,
                        repeats: 1,
                    },
                    EncoderStep::Control(EncoderControl::Application(new_application)),
                ];
                EncoderScenario {
                    sample_rate,
                    layout: EncoderLayout::Surround {
                        channels,
                        mapping_family: 255,
                    },
                    application,
                    steps: start.into_iter().chain(steps).collect(),
                }
            },
        )
}

/// Returns the control that enables DTX before the first frame in a third of the scenarios.
fn dtx_setup() -> impl Strategy<Value = Option<EncoderStep>> {
    let enable = EncoderStep::Control(EncoderControl::Dtx(1));
    prop::option::weighted(1.0 / 3.0, Just(enable))
}

fn stream() -> impl Strategy<Value = Stream> {
    let segment = (
        prop::collection::vec(encoder_control(), 0..4),
        signal(),
        prop::sample::select(FRAME_UNITS),
        1..=6usize,
    )
        .prop_map(|(controls, signal, frame_units, frames)| Segment {
            controls,
            signal,
            frame_units,
            frames,
        });
    (
        prop::sample::select(Float::SAMPLE_RATES),
        layout(),
        prop::sample::select(&APPLICATIONS[..3]),
        prop::collection::vec(segment, 1..=3),
    )
        .prop_map(|(sample_rate, layout, application, segments)| Stream {
            sample_rate,
            layout,
            application,
            segments,
        })
}

fn decoder_step() -> impl Strategy<Value = DecoderStep> {
    let control = prop_oneof![
        (-40_000..40_000i32).prop_map(DecoderOp::SetGain),
        (-1..=11i32).prop_map(DecoderOp::SetComplexity),
        (-1..=2i32).prop_map(DecoderOp::SetPhaseInversionDisabled),
        (-1..=2i32).prop_map(DecoderOp::SetIgnoreExtensions),
        Just(DecoderOp::Reset),
    ];
    let reception = prop_oneof![
        6 => Just(Reception::Received),
        1 => (any::<usize>(), 1..=255u8).prop_map(|(at, xor)| Reception::Corrupted { at, xor }),
        1 => any::<usize>().prop_map(|keep| Reception::Truncated { keep }),
        1 => Just(Reception::Lost),
        1 => Just(Reception::LostWithFec),
    ];
    let format = prop_oneof![
        Just(SampleFormat::I16),
        Just(SampleFormat::I24),
        Just(SampleFormat::F32),
    ];
    let size = prop_oneof![
        6 => Just(DecodeSize::Exact),
        2 => Just(DecodeSize::Max),
        1 => (0..=6000u16).prop_map(DecodeSize::Raw),
    ];
    (
        prop::option::weighted(0.1, control),
        reception,
        format,
        size,
    )
        .prop_map(|(control, reception, format, size)| DecoderStep {
            control,
            reception,
            format,
            size,
        })
}

fn decoder_scenario<A: Reference>() -> impl Strategy<Value = DecoderScenario> {
    (
        stream(),
        prop::sample::select(A::SAMPLE_RATES),
        prop::collection::vec(decoder_step(), 1..24),
    )
        .prop_map(|(stream, decoder_rate, steps)| DecoderScenario {
            stream,
            decoder_rate,
            steps,
        })
}

fn output_layout() -> impl Strategy<Value = OutputLayout> {
    let entry = prop::option::weighted(0.8, any::<Index>());
    prop_oneof![
        prop::collection::vec(entry, 1..=12).prop_map(OutputLayout::Table),
        (any::<Index>(), prop::collection::vec(any::<i16>(), 1..=16)).prop_map(
            |(channels, coefficients)| OutputLayout::Demixing {
                channels,
                coefficients,
            }
        ),
    ]
}

fn arch_level() -> impl Strategy<Value = i32> {
    prop::sample::select(parity::arch_levels())
}

fn frame_size(frame_units: usize, rate: i32) -> usize {
    frame_units * usize::try_from(rate).unwrap_or(0) / 400
}

fn fail(context: &str, divergence: parity::Divergence) -> TestCaseError {
    TestCaseError::fail(format!("{context}: {divergence:?}"))
}

fn run_encoder<A: Reference>(
    arithmetic: A,
    scenario: &EncoderScenario,
) -> Result<(), TestCaseError> {
    let sample_rate = SampleRate::try_from(scenario.sample_rate).expect("valid rate");
    let application = Application::try_from(scenario.application).expect("valid application");
    let Some(mut pair) = MultistreamEncoderPair::with_arithmetic(
        arithmetic,
        sample_rate,
        &scenario.layout,
        application,
    )
    .map_err(|d| fail("create", d))?
    else {
        return Ok(());
    };
    let channels = usize::try_from(pair.layout().channels).expect("positive channels");
    let mut t = 0;
    for (index, step) in scenario.steps.iter().enumerate() {
        let (op, repeats) = match step {
            EncoderStep::Control(control) => (EncoderOp::Set(*control), 1),
            EncoderStep::Reset => (EncoderOp::Reset, 1),
            EncoderStep::Encode {
                signal,
                frame_units,
                format,
                raw,
                max_bytes,
                repeats,
            } => {
                let size = frame_size(*frame_units, scenario.sample_rate);
                let pcm = render(signal, size, channels, scenario.sample_rate, &mut t);
                let encode = EncoderOp::Encode {
                    pcm: convert(pcm, *format, raw),
                    max_bytes: *max_bytes,
                };
                (encode, *repeats)
            }
        };
        for _ in 0..repeats {
            pair.apply(&op)
                .map_err(|d| fail(&format!("op {index}"), d))?;
        }
    }
    Ok(())
}

/// A packet and its duration in 2.5 ms units.
type TimedPacket = (Vec<u8>, usize);

/// Encodes `stream` with the C encoder and returns it with its packets, or `None` if C rejects
/// the layout.
fn encode(stream: &Stream) -> Option<(CMultistreamEncoder, Vec<TimedPacket>)> {
    let mut encoder =
        CMultistreamEncoder::new(stream.sample_rate, &stream.layout, stream.application).ok()?;
    let channels = usize::try_from(encoder.layout().channels).ok()?;
    let mut t = 0;
    let mut packets = Vec::new();
    for segment in &stream.segments {
        for control in &segment.controls {
            encoder.set(*control);
        }
        let size = frame_size(segment.frame_units, stream.sample_rate);
        for _ in 0..segment.frames {
            let pcm = render(&segment.signal, size, channels, stream.sample_rate, &mut t);
            if let Ok(packet) = encoder.encode(&Pcm::I16(pcm), MAX_PACKET) {
                packets.push((packet, segment.frame_units));
            }
        }
    }
    Some((encoder, packets))
}

fn run_decoder<A: Reference>(
    arithmetic: A,
    scenario: &DecoderScenario,
    output: &OutputLayout,
) -> Result<(), TestCaseError> {
    let Some((encoder, packets)) = encode(&scenario.stream) else {
        return Ok(());
    };
    if packets.is_empty() {
        return Ok(());
    }
    let encoded = encoder.layout();
    decode(arithmetic, scenario, &packets, encoded)?;
    decode(
        arithmetic,
        scenario,
        &packets,
        &output.stream_layout(encoded),
    )
}

fn decode<A: Reference>(
    arithmetic: A,
    scenario: &DecoderScenario,
    packets: &[TimedPacket],
    layout: &StreamLayout,
) -> Result<(), TestCaseError> {
    let sample_rate = SampleRate::try_from(scenario.decoder_rate).expect("valid rate");
    let Some(mut pair) = MultistreamDecoderPair::with_arithmetic(arithmetic, sample_rate, layout)
        .map_err(|d| fail(&format!("create {layout:?}"), d))?
    else {
        return Ok(());
    };
    for (index, step) in scenario.steps.iter().enumerate() {
        if let Some(control) = &step.control {
            pair.apply(control)
                .map_err(|d| fail(&format!("control {index}"), d))?;
        }
        let (packet, frame_units) = &packets[index % packets.len()];
        let exact = u16::try_from(frame_size(*frame_units, scenario.decoder_rate)).unwrap_or(0);
        let frame_size = match step.size {
            DecodeSize::Exact => exact,
            DecodeSize::Max => u16::try_from(scenario.decoder_rate * 3 / 25).unwrap_or(0),
            DecodeSize::Raw(size) => size,
        };
        let (packet, part, frame_size) = match step.reception {
            Reception::Received => (packet.clone(), PacketPart::Audio, frame_size),
            Reception::Corrupted { at, xor } => {
                let mut packet = packet.clone();
                if !packet.is_empty() {
                    let at = at % packet.len();
                    packet[at] ^= xor;
                }
                (packet, PacketPart::Audio, frame_size)
            }
            Reception::Truncated { keep } => {
                let keep = keep % (packet.len() + 1);
                (packet[..keep].to_vec(), PacketPart::Audio, frame_size)
            }
            Reception::Lost => (Vec::new(), PacketPart::Audio, exact),
            Reception::LostWithFec => (packet.clone(), PacketPart::Fec, exact),
        };
        let op = DecoderOp::Decode {
            packet,
            part,
            format: step.format,
            frame_size,
        };
        pair.apply(&op)
            .map_err(|d| fail(&format!("decode {index} to {layout:?}"), d))?;
    }
    Ok(())
}

fn multistream_encoder_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(
        scenario in prop_oneof![8 => encoder_scenario::<A>(), 1 => rejected_application::<A>()],
        level in arch_level(),
    )| {
        parity::set_arch_cap(level);
        run_encoder(arithmetic, &scenario)?;
    });
}

fn multistream_decoder_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(
        scenario in decoder_scenario::<A>(),
        level in arch_level(),
        output in output_layout(),
    )| {
        parity::set_arch_cap(level);
        run_decoder(arithmetic, &scenario, &output)?;
    });
}

fn every_projection_order_matches_c<A: Reference>(arithmetic: A) {
    let signal = Signal::Sine {
        hz: 220,
        amplitude: 8000,
    };
    for order in 1..=5 {
        for non_diegetic_channels in [0, 2] {
            let layout = EncoderLayout::Projection {
                channels: (order + 1) * (order + 1) + non_diegetic_channels,
            };
            let steps = [Format::I16, Format::I24(256), Format::F32(1.0)].map(|format| {
                EncoderStep::Encode {
                    signal: signal.clone(),
                    frame_units: 8,
                    format,
                    raw: Vec::new(),
                    max_bytes: MAX_PACKET,
                    repeats: 1,
                }
            });
            run_encoder(
                arithmetic,
                &EncoderScenario {
                    sample_rate: 48_000,
                    layout: layout.clone(),
                    application: OPUS_APPLICATION_AUDIO,
                    steps: steps.to_vec(),
                },
            )
            .expect("matches C");

            let stream = Stream {
                sample_rate: 48_000,
                layout,
                application: OPUS_APPLICATION_AUDIO,
                segments: vec![Segment {
                    controls: Vec::new(),
                    signal: signal.clone(),
                    frame_units: 8,
                    frames: 3,
                }],
            };
            let (encoder, packets) = encode(&stream).expect("supported order");
            let formats = [SampleFormat::I16, SampleFormat::I24, SampleFormat::F32];
            let steps = formats.map(|format| DecoderStep {
                control: None,
                reception: Reception::Received,
                format,
                size: DecodeSize::Exact,
            });
            let scenario = DecoderScenario {
                stream,
                decoder_rate: 48_000,
                steps: steps.to_vec(),
            };
            decode(arithmetic, &scenario, &packets, encoder.layout()).expect("matches C");
        }
    }
}

fn output_above_twice_full_scale_matches_c_in_24_bits<A: Reference>(arithmetic: A) {
    let layouts = [
        EncoderLayout::Surround {
            channels: 6,
            mapping_family: 1,
        },
        EncoderLayout::Projection { channels: 4 },
    ];
    for layout in layouts {
        let stream = Stream {
            sample_rate: 48_000,
            layout,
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
        };
        let (encoder, packets) = encode(&stream).expect("valid layout");
        let steps = packets
            .iter()
            .map(|_| DecoderStep {
                control: Some(DecoderOp::SetGain(20 << 8)),
                reception: Reception::Received,
                format: SampleFormat::I24,
                size: DecodeSize::Exact,
            })
            .collect();
        let scenario = DecoderScenario {
            stream,
            decoder_rate: 48_000,
            steps,
        };
        decode(arithmetic, &scenario, &packets, encoder.layout()).expect("matches C");
    }
}

fn typed_controls_reject_the_values_c_rejects<A: Reference>(arithmetic: A) {
    let layouts = [
        EncoderLayout::Surround {
            channels: 6,
            mapping_family: 1,
        },
        EncoderLayout::Projection { channels: 9 },
    ];
    for layout in &layouts {
        let mut encoder = MultistreamEncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            layout,
            Application::Audio,
        )
        .expect("both encoders accept the layout")
        .expect("valid layout");
        for &value in CONTROL_PROBES {
            // C's multistream encoder stores any duration and fails the next encode instead.
            let controls = encoder_controls(value).into_iter().filter(|control| {
                !matches!(control, EncoderControl::ExpertFrameDuration(v)
                    if !(OPUS_FRAMESIZE_ARG..=OPUS_FRAMESIZE_120_MS).contains(v))
            });
            for control in controls {
                if let Err(divergence) = encoder.apply(&EncoderOp::Set(control)) {
                    panic!("{layout:?} {control:?}: {divergence:?}");
                }
            }
        }
        let mut decoder = MultistreamDecoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            encoder.layout(),
        )
        .expect("both decoders accept the layout")
        .expect("valid layout");
        for &value in CONTROL_PROBES {
            let op = DecoderOp::SetComplexity(value);
            if let Err(divergence) = decoder.apply(&op) {
                panic!("{layout:?} {op:?}: {divergence:?}");
            }
        }
    }
}

/// A change from SILK to CELT clears the surround mask of the frame.
fn surround_mask_after_a_mode_change_matches_c<A: Reference>(arithmetic: A) {
    let encode = |signal, frame_units| EncoderStep::Encode {
        signal,
        frame_units,
        format: Format::I16,
        raw: Vec::new(),
        max_bytes: MAX_PACKET,
        repeats: 1,
    };
    let scenario = EncoderScenario {
        sample_rate: 8000,
        layout: EncoderLayout::Surround {
            channels: 3,
            mapping_family: 1,
        },
        application: OPUS_APPLICATION_VOIP,
        steps: vec![
            encode(
                Signal::Square {
                    hz: 340,
                    amplitude: 10_581,
                },
                4,
            ),
            encode(
                Signal::Sine {
                    hz: 2265,
                    amplitude: -5528,
                },
                1,
            ),
        ],
    };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        run_encoder(arithmetic, &scenario).expect("matches C");
    }
}

/// At a very low bitrate, the first stream codes no frame and still accepts a new application, which
/// a later stream then rejects. The lookahead follows the first stream.
fn lookahead_after_a_rejected_application_matches_c<A: Reference>(arithmetic: A) {
    let scenario = EncoderScenario {
        sample_rate: 12_000,
        layout: EncoderLayout::Surround {
            channels: 3,
            mapping_family: 255,
        },
        application: OPUS_APPLICATION_VOIP,
        steps: vec![
            EncoderStep::Control(EncoderControl::Bitrate(3267)),
            EncoderStep::Control(EncoderControl::Vbr(0)),
            EncoderStep::Encode {
                signal: Signal::Silence,
                frame_units: 16,
                format: Format::I16,
                raw: Vec::new(),
                max_bytes: MAX_PACKET,
                repeats: 1,
            },
            EncoderStep::Control(EncoderControl::Application(
                OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            )),
        ],
    };
    run_encoder(arithmetic, &scenario).expect("matches C");
}

/// A program can change the application of a single stream. The lookahead follows the first stream.
fn lookahead_with_one_application_changed_matches_c<A: Reference>(arithmetic: A) {
    let layouts = [
        EncoderLayout::Surround {
            channels: 2,
            mapping_family: 255,
        },
        EncoderLayout::Projection { channels: 4 },
    ];
    for layout in layouts {
        for stream in 0..2 {
            let mut pair = MultistreamEncoderPair::with_arithmetic(
                arithmetic,
                SampleRate::Hz48000,
                &layout,
                Application::Voip,
            )
            .expect("matches C")
            .expect("valid layout");
            let control = EncoderControl::Application(OPUS_APPLICATION_RESTRICTED_LOWDELAY);
            pair.apply_to_stream(stream, &EncoderOp::Set(control))
                .expect("matches C");
        }
    }
}

/// A program can use the codec of a single stream directly, also between packets of all streams.
fn single_streams_between_packets_of_all_streams_match_c<A: Reference>(arithmetic: A) {
    let layouts = [
        EncoderLayout::Surround {
            channels: 6,
            mapping_family: 1,
        },
        EncoderLayout::Projection { channels: 4 },
    ];
    for layout in &layouts {
        let mut encoder = MultistreamEncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            layout,
            Application::Audio,
        )
        .expect("matches C")
        .expect("valid layout");
        let layout = encoder.layout().clone();
        let mut decoder =
            MultistreamDecoderPair::with_arithmetic(arithmetic, SampleRate::Hz48000, &layout)
                .expect("matches C")
                .expect("valid layout");
        let mut t = 0;
        let mut encode = |channels| {
            let noise = Signal::Noise { amplitude: 9000 };
            EncoderOp::Encode {
                pcm: Pcm::I16(render(&noise, 960, channels, 48000, &mut t)),
                max_bytes: MAX_PACKET,
            }
        };
        let decode = |packet: &[u8]| {
            assert!(!packet.is_empty());
            DecoderOp::Decode {
                packet: packet.to_vec(),
                part: PacketPart::Audio,
                format: SampleFormat::I16,
                frame_size: 960,
            }
        };
        let channels = usize::try_from(layout.channels).expect("positive channels");
        for stream in 0..u8::try_from(layout.streams).expect("few streams") {
            for _ in 0..2 {
                encoder.apply(&encode(channels)).expect("matches C");
                decoder
                    .apply(&decode(encoder.last_packet()))
                    .expect("matches C");
                encoder
                    .apply_to_stream(stream, &encode(layout.stream_channels(stream)))
                    .expect("matches C");
                decoder
                    .apply_to_stream(stream, &decode(encoder.last_packet()))
                    .expect("matches C");
                encoder
                    .apply_to_stream(stream, &EncoderOp::Reset)
                    .expect("matches C");
            }
        }
    }
}

arithmetic_tests! {
    multistream_encoder_matches_c,
    multistream_decoder_matches_c,
    every_projection_order_matches_c,
    output_above_twice_full_scale_matches_c_in_24_bits,
    typed_controls_reject_the_values_c_rejects,
    surround_mask_after_a_mode_change_matches_c,
    lookahead_after_a_rejected_application_matches_c,
    lookahead_with_one_application_changed_matches_c,
    single_streams_between_packets_of_all_streams_match_c,
}
