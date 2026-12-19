#![cfg(feature = "tools")]

use std::f64::consts::TAU;

use opurs::internals::{
    OPUS_APPLICATION_AUDIO, OPUS_APPLICATION_RESTRICTED_LOWDELAY, OPUS_APPLICATION_VOIP, OPUS_AUTO,
    OPUS_BANDWIDTH_FULLBAND, OPUS_BANDWIDTH_MEDIUMBAND, OPUS_BANDWIDTH_NARROWBAND,
    OPUS_BANDWIDTH_SUPERWIDEBAND, OPUS_BANDWIDTH_WIDEBAND, OPUS_BITRATE_MAX,
    OPUS_SET_BANDWIDTH_REQUEST, OPUS_SET_BITRATE_REQUEST, OPUS_SET_COMPLEXITY_REQUEST,
    OPUS_SET_DTX_REQUEST, OPUS_SET_FORCE_CHANNELS_REQUEST, OPUS_SET_INBAND_FEC_REQUEST,
    OPUS_SET_MAX_BANDWIDTH_REQUEST, OPUS_SET_PACKET_LOSS_PERC_REQUEST, OPUS_SET_SIGNAL_REQUEST,
    OPUS_SET_VBR_CONSTRAINT_REQUEST, OPUS_SET_VBR_REQUEST, OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE,
};
use opurs::opus_private::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_SET_FORCE_MODE_REQUEST,
};
use opurs::tools::parity::{CEncoder, DecoderOp, DecoderPair, PacketPart, SampleFormat};
use opurs::{opus_packet_get_nb_samples, opus_packet_parse, Channels, SampleRate};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[cfg(not(feature = "qext"))]
const SAMPLE_RATES: &[i32] = &[8000, 12000, 16000, 24000, 48000];
#[cfg(feature = "qext")]
const SAMPLE_RATES: &[i32] = &[8000, 12000, 16000, 24000, 48000, 96000];
/// Encoder frame durations, in units of 2.5 ms.
const FRAME_UNITS: &[i32] = &[1, 2, 4, 8, 16, 24, 32, 40, 48];

#[derive(Clone, Debug)]
enum Signal {
    Silence,
    Sine { hz: u16, amplitude: i16 },
    Square { hz: u16, amplitude: i16 },
    Noise { amplitude: i16 },
    Impulses { period: u16, amplitude: i16 },
}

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
    Corrupted { at: usize, xor: u8 },
    Truncated { keep: usize },
    Lost,
    LostWithFec,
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

/// A stream and a decoder, with `steps` applied to the packets in turn and repeated as needed.
#[derive(Clone, Debug)]
struct Scenario {
    stream: Stream,
    decoder_rate: i32,
    decoder_channels: i32,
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
    prop_oneof![rate, shape]
}

fn signal() -> impl Strategy<Value = Signal> {
    prop_oneof![
        Just(Signal::Silence),
        (20..20_000u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Sine { hz, amplitude }),
        (20..5_000u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Square { hz, amplitude }),
        any::<i16>().prop_map(|amplitude| Signal::Noise { amplitude }),
        (1..2_000u16, any::<i16>())
            .prop_map(|(period, amplitude)| Signal::Impulses { period, amplitude }),
    ]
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
        prop::sample::select(SAMPLE_RATES),
        1..=2i32,
        prop::sample::select(
            &[
                OPUS_APPLICATION_VOIP,
                OPUS_APPLICATION_AUDIO,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            ][..],
        ),
        prop::collection::vec(segment, 1..=4),
    )
        .prop_map(|(sample_rate, channels, application, segments)| Stream {
            sample_rate,
            channels,
            application,
            segments,
        })
}

/// Caps a decoder rate at 48 kHz, because opurs 96 kHz decoders reject SILK and hybrid packets
/// (ledger `perf-architecture/qext-96k-silk-decode-rejected`).
fn cap_decoder_rate(rate: i32) -> i32 {
    rate.min(48_000)
}

/// Lowers complexities 5 to 10 to 4 when deep PLC is compiled in.
///
/// From complexity 5, C conceals with its built-in DNN weights. The port neither
/// loads them by default nor uses them for CELT (ledger
/// `dnn-osce-dred/decoder-dnn-weights-not-autoloaded` and
/// `celt-codec/deep-plc-celt-conceal-missing`).
fn cap_decoder_complexity(complexity: i32) -> i32 {
    if cfg!(feature = "deep-plc") && (5..=10).contains(&complexity) {
        4
    } else {
        complexity
    }
}

fn decoder_control() -> impl Strategy<Value = DecoderOp> {
    prop_oneof![
        (-40_000..40_000i32).prop_map(DecoderOp::SetGain),
        (-1..=11i32).prop_map(|c| DecoderOp::SetComplexity(cap_decoder_complexity(c))),
        any::<bool>().prop_map(DecoderOp::SetPhaseInversionDisabled),
        any::<bool>().prop_map(DecoderOp::SetIgnoreExtensions),
        Just(DecoderOp::Reset),
    ]
}

fn reception(network: Network) -> BoxedStrategy<Reception> {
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
        ]
        .boxed(),
    }
}

fn step(network: Network) -> impl Strategy<Value = Step> {
    (
        prop::option::weighted(0.1, decoder_control()),
        reception(network),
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

fn scenario(network: Network) -> impl Strategy<Value = Scenario> {
    (
        stream(),
        prop::sample::select(SAMPLE_RATES).prop_map(cap_decoder_rate),
        1..=2i32,
        prop::collection::vec(step(network), 1..48),
    )
        .prop_map(|(stream, decoder_rate, decoder_channels, steps)| Scenario {
            stream,
            decoder_rate,
            decoder_channels,
            steps,
        })
}

/// Renders one frame of interleaved PCM, advancing the sample clock `t`.
fn render(signal: &Signal, frame_size: usize, channels: usize, rate: i32, t: &mut u64) -> Vec<i16> {
    let mut noise = (*t as u32).wrapping_mul(2_654_435_761) | 1;
    let mut pcm = Vec::with_capacity(frame_size * channels);
    for _ in 0..frame_size {
        let phase = *t as f64 / f64::from(rate);
        for channel in 0..channels {
            let hz_scale = 1.0 + 0.5 * channel as f64;
            let sample = match *signal {
                Signal::Silence => 0.0,
                Signal::Sine { hz, amplitude } => {
                    f64::from(amplitude) * (TAU * f64::from(hz) * hz_scale * phase).sin()
                }
                Signal::Square { hz, amplitude } => {
                    let s = (TAU * f64::from(hz) * hz_scale * phase).sin();
                    f64::from(amplitude) * s.signum()
                }
                Signal::Noise { amplitude } => {
                    noise ^= noise << 13;
                    noise ^= noise >> 17;
                    noise ^= noise << 5;
                    f64::from(amplitude) * (f64::from(noise) / f64::from(u32::MAX) * 2.0 - 1.0)
                }
                Signal::Impulses { period, amplitude } => {
                    if *t % u64::from(period) == channel as u64 {
                        f64::from(amplitude)
                    } else {
                        0.0
                    }
                }
            };
            pcm.push(sample as i16);
        }
        *t += 1;
    }
    pcm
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

/// Returns whether `op` runs loss handling: concealment for an empty or one-byte frame, or FEC
/// decoding.
fn runs_loss_handling(op: &DecoderOp) -> bool {
    match op {
        DecoderOp::Decode { packet, part, .. } => {
            *part == PacketPart::Fec
                || packet.is_empty()
                || opus_packet_parse(packet)
                    .is_ok_and(|parsed| parsed.frames.iter().any(|f| f.size <= 1))
        }
        DecoderOp::SetGain(_)
        | DecoderOp::SetComplexity(_)
        | DecoderOp::SetPhaseInversionDisabled(_)
        | DecoderOp::SetIgnoreExtensions(_)
        | DecoderOp::Reset => false,
    }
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
        let duration = opus_packet_get_nb_samples(packet, rate)
            .ok()
            .and_then(|n| u16::try_from(n).ok());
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
        other => format!("{other:?}"),
    }
}

/// Runs `scenario` through opurs and C and fails on the first divergence.
fn run(scenario: &Scenario, network: Network) -> Result<(), TestCaseError> {
    let packets = encode(&scenario.stream);
    let sample_rate = SampleRate::try_from(scenario.decoder_rate).expect("valid rate");
    let channels = Channels::try_from(scenario.decoder_channels).expect("valid channels");
    let mut pair = DecoderPair::new(sample_rate, channels)
        .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    for (index, op) in build_decoder_ops(scenario, &packets, network)
        .iter()
        .enumerate()
    {
        pair.apply(op)
            .map_err(|d| TestCaseError::fail(format!("op {index} {}: {d:?}", format_op(op))))?;
    }
    Ok(())
}

proptest! {
    #[test]
    fn decoder_matches_c_on_received_packets(scenario in scenario(Network::Reliable)) {
        run(&scenario, Network::Reliable)?;
    }

    #[test]
    fn decoder_matches_c_through_packet_loss(scenario in scenario(Network::Lossy)) {
        run(&scenario, Network::Lossy)?;
    }
}
