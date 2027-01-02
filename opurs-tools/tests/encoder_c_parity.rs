mod test_common;

use std::iter;

use libopus_sys::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_CELT, OPUS_APPLICATION_RESTRICTED_LOWDELAY,
    OPUS_APPLICATION_RESTRICTED_SILK, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BANDWIDTH_WIDEBAND,
    OPUS_BITRATE_MAX, OPUS_FRAMESIZE_120_MS, OPUS_FRAMESIZE_ARG, OPUS_SIGNAL_MUSIC,
    OPUS_SIGNAL_VOICE,
};
#[cfg(any(feature = "qext", all(feature = "dred", feature = "builtin-weights")))]
use opurs::Float;
use opurs::{
    Application, Bandwidth, Channels, Complexity, Dtx, Encoder, Mode, SampleRate, packet::Packet,
};
use opurs_tools::parity::{
    self, DecoderOp, DecoderPair, EncoderControl, EncoderOp, EncoderPair, PacketPart, PacketShape,
    Pcm, Reference, SampleFormat,
};
use proptest::{prelude::*, sample::Index, test_runner::TestCaseError};
use test_common::{
    CONTROL_PROBES, arithmetic_tests, encoder_controls,
    signal::{Format, Signal, convert, format, raw_samples, render, repeats, signal},
};

/// Valid frame durations, in units of 2.5 ms.
const FRAME_UNITS: &[usize] = &[1, 2, 4, 8, 16, 24, 32, 40, 48];
/// Bytes of the largest output buffer.
const MAX_PACKET: u16 = 4000;
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
const TONE: Signal = Signal::Sine {
    hz: 440,
    amplitude: 8000,
};

/// The length of an encode call's input.
#[derive(Clone, Copy, Debug)]
enum Duration {
    /// A valid duration, in units of 2.5 ms.
    Units(usize),
    /// A raw number of samples per channel, mostly invalid.
    Samples(u16),
}

/// The encoder actions for a single frame.
#[derive(Clone, Debug)]
struct Step {
    before: Vec<EncoderOp>,
    signal: Signal,
    duration: Duration,
    format: Format,
    /// The bits of samples that replace those of the signal.
    raw: Vec<(Index, u32)>,
    max_bytes: u16,
    /// How often the encoder codes the frame.
    repeats: usize,
}

/// An encoder configuration and the frames it encodes.
#[derive(Clone, Debug)]
struct Scenario {
    sample_rate: i32,
    channels: i32,
    application: i32,
    steps: Vec<Step>,
}

fn flag() -> impl Strategy<Value = i32> {
    -1..=2i32
}

fn encoder_control() -> impl Strategy<Value = EncoderControl> {
    let rate = prop_oneof![
        prop_oneof![
            Just(OPUS_AUTO),
            Just(OPUS_BITRATE_MAX),
            -10..=0i32,
            // C raises these to 500.
            1..=499i32,
            500..=2_000_000i32,
            1..=i32::MAX
        ]
        .prop_map(EncoderControl::Bitrate),
        (-1..=11i32).prop_map(EncoderControl::Complexity),
        flag().prop_map(EncoderControl::Vbr),
        flag().prop_map(EncoderControl::VbrConstraint),
        (-1..=3i32).prop_map(EncoderControl::InbandFec),
        (-1..=101i32).prop_map(EncoderControl::PacketLossPerc),
        flag().prop_map(EncoderControl::Dtx),
    ];
    // DRED needs a duration and a loss rate, so it gets a larger share of the controls.
    #[cfg(all(feature = "dred", feature = "builtin-weights"))]
    let rate = prop_oneof![
        3 => rate,
        2 => prop_oneof![-1..=105i32, 1..=104i32].prop_map(EncoderControl::DredDuration),
    ];
    let shape = prop_oneof![
        prop_oneof![
            Just(OPUS_APPLICATION_VOIP),
            Just(OPUS_APPLICATION_AUDIO),
            Just(OPUS_APPLICATION_RESTRICTED_LOWDELAY),
            Just(OPUS_APPLICATION_RESTRICTED_SILK),
            Just(OPUS_APPLICATION_RESTRICTED_CELT),
            Just(0)
        ]
        .prop_map(EncoderControl::Application),
        prop_oneof![
            Just(OPUS_AUTO),
            Just(OPUS_SIGNAL_VOICE),
            Just(OPUS_SIGNAL_MUSIC),
            Just(0)
        ]
        .prop_map(EncoderControl::Signal),
        prop_oneof![Just(OPUS_AUTO), 1100..=1106i32].prop_map(EncoderControl::Bandwidth),
        (1100..=1106i32).prop_map(EncoderControl::MaxBandwidth),
        prop_oneof![Just(OPUS_AUTO), -1..=3i32].prop_map(EncoderControl::ForceChannels),
        (7..=25i32).prop_map(EncoderControl::LsbDepth),
        (OPUS_FRAMESIZE_ARG - 1..=OPUS_FRAMESIZE_120_MS + 1)
            .prop_map(EncoderControl::ExpertFrameDuration),
        flag().prop_map(EncoderControl::PredictionDisabled),
        flag().prop_map(EncoderControl::PhaseInversionDisabled),
        prop_oneof![
            Just(OPUS_AUTO),
            Just(MODE_SILK_ONLY),
            Just(MODE_HYBRID),
            Just(MODE_CELT_ONLY),
            Just(999)
        ]
        .prop_map(EncoderControl::ForceMode),
    ];
    #[cfg(feature = "qext")]
    let shape = prop_oneof![5 => shape, 1 => flag().prop_map(EncoderControl::Qext)];
    prop_oneof![rate, shape]
}

fn control_op() -> impl Strategy<Value = EncoderOp> {
    prop_oneof![
        20 => encoder_control().prop_map(EncoderOp::Set),
        1 => Just(EncoderOp::Reset),
    ]
}

fn step() -> impl Strategy<Value = Step> {
    (
        prop::collection::vec(control_op(), 0..4),
        signal(),
        prop_oneof![
            8 => prop::sample::select(FRAME_UNITS).prop_map(Duration::Units),
            1 => (0..6_000u16).prop_map(Duration::Samples),
        ],
        format(),
        raw_samples(),
        prop_oneof![
            6 => Just(MAX_PACKET),
            1 => 0..=200u16,
            1 => 201..MAX_PACKET,
        ],
        repeats(),
    )
        .prop_map(
            |(before, signal, duration, format, raw, max_bytes, repeats)| Step {
                before,
                signal,
                duration,
                format,
                raw,
                max_bytes,
                repeats,
            },
        )
}

fn scenario<A: Reference>() -> impl Strategy<Value = Scenario> {
    (
        prop::sample::select(A::SAMPLE_RATES),
        1..=2i32,
        prop::sample::select(
            &[
                OPUS_APPLICATION_VOIP,
                OPUS_APPLICATION_AUDIO,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY,
                OPUS_APPLICATION_RESTRICTED_SILK,
                OPUS_APPLICATION_RESTRICTED_CELT,
            ][..],
        ),
        prop::collection::vec(step(), 1..24),
        dred_setup(),
        dtx_setup(),
    )
        .prop_map(
            |(sample_rate, channels, application, mut steps, dred, dtx)| {
                if let Some(first) = steps.first_mut() {
                    first.before.splice(0..0, dred.into_iter().chain(dtx));
                }
                Scenario {
                    sample_rate,
                    channels,
                    application,
                    steps,
                }
            },
        )
}

/// Returns controls that enable DRED from the first frame in half the scenarios.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn dred_setup() -> impl Strategy<Value = Vec<EncoderOp>> {
    prop_oneof![
        Just(Vec::new()),
        (1..=50i32, 1..=104i32).prop_map(|(loss, duration)| vec![
            EncoderOp::Set(EncoderControl::PacketLossPerc(loss)),
            EncoderOp::Set(EncoderControl::DredDuration(duration)),
        ]),
    ]
}

#[cfg(not(all(feature = "dred", feature = "builtin-weights")))]
fn dred_setup() -> impl Strategy<Value = Vec<EncoderOp>> {
    Just(Vec::new())
}

/// Returns the control that enables DTX from the first frame in a third of the scenarios.
fn dtx_setup() -> impl Strategy<Value = Option<EncoderOp>> {
    prop::option::weighted(1.0 / 3.0, Just(EncoderOp::Set(EncoderControl::Dtx(1))))
}

/// Generates frames 15 to 30 dB below the first one, coded by CELT with DTX.
///
/// The encoder codes a frame as a pause only if it is 25 dB below the peak. Below complexity 7, the
/// limit is 22 dB, and only DRED uses it.
fn quiet_scenario<A: Reference>() -> impl Strategy<Value = Scenario> {
    (
        scenario::<A>(),
        5..=10i32,
        prop::collection::vec(15.0..30.0f32, 1..24),
    )
        .prop_map(|(mut scenario, complexity, levels)| {
            let mut loud = scenario.steps.swap_remove(0);
            let quiet: Vec<_> = levels
                .into_iter()
                .map(|decibels| {
                    let mut step = Step {
                        before: Vec::new(),
                        repeats: 1,
                        ..loud.clone()
                    };
                    step.signal.attenuate(decibels);
                    step
                })
                .collect();
            let setup = [
                EncoderControl::Dtx(1),
                EncoderControl::Complexity(complexity),
                EncoderControl::ForceMode(MODE_CELT_ONLY),
            ];
            loud.before.extend(setup.map(EncoderOp::Set));
            scenario.steps = iter::once(loud).chain(quiet).collect();
            scenario
        })
}

/// Turns the scenario's steps into encoder operations.
fn build_encoder_ops(scenario: &Scenario) -> Vec<EncoderOp> {
    let channels = usize::try_from(scenario.channels).expect("1 or 2 channels");
    let rate = usize::try_from(scenario.sample_rate).expect("positive rate");
    let mut t = 0u64;
    let mut ops = Vec::new();
    for step in &scenario.steps {
        ops.extend(step.before.iter().cloned());
        let frame_size = match step.duration {
            Duration::Units(units) => rate / 400 * units,
            Duration::Samples(samples) => usize::from(samples),
        };
        let samples = render(
            &step.signal,
            frame_size,
            channels,
            scenario.sample_rate,
            &mut t,
        );
        let encode = EncoderOp::Encode {
            pcm: convert(samples, step.format, &step.raw),
            max_bytes: step.max_bytes,
        };
        ops.extend(iter::repeat_n(encode, step.repeats));
    }
    ops
}

/// Formats `op` for a failure message, showing a frame's sample count only.
fn format_op(op: &EncoderOp) -> String {
    match op {
        EncoderOp::Encode { pcm, max_bytes } => {
            let format = match pcm {
                Pcm::I16(_) => "i16",
                Pcm::I24(_) => "i24",
                Pcm::F32(_) => "f32",
            };
            format!(
                "Encode {{ {format}, samples: {}, max_bytes: {max_bytes} }}",
                pcm.len()
            )
        }
        EncoderOp::Set(_) | EncoderOp::Reset => format!("{op:?}"),
    }
}

/// Runs `scenario` through opurs and C and fails on the first divergence.
fn run<A: Reference>(arithmetic: A, scenario: &Scenario) -> Result<(), TestCaseError> {
    let sample_rate = SampleRate::try_from(scenario.sample_rate).expect("valid rate");
    let channels = Channels::try_from(scenario.channels).expect("valid channels");
    let application = Application::try_from(scenario.application).expect("valid application");
    let mut pair = EncoderPair::with_arithmetic(arithmetic, sample_rate, channels, application)
        .map_err(|d| TestCaseError::fail(format!("create: {d:?}")))?;
    for (index, op) in build_encoder_ops(scenario).iter().enumerate() {
        pair.apply(op)
            .map_err(|d| TestCaseError::fail(format!("op {index} {}: {d:?}", format_op(op))))?;
    }
    Ok(())
}

fn arch_level() -> impl Strategy<Value = i32> {
    prop::sample::select(parity::arch_levels())
}

fn encoder_matches_c<A: Reference>(arithmetic: A) {
    proptest!(|(
        scenario in prop_oneof![8 => scenario::<A>(), 1 => quiet_scenario::<A>()],
        level in arch_level(),
    )| {
        parity::set_arch_cap(level);
        run(arithmetic, &scenario)?;
    });
}

#[cfg(feature = "qext")]
proptest! {
    // QEXT payloads start at 80 kbit/s per channel. Few of the scenarios above reach that in
    // stereo at 96 kHz.
    #[test]
    fn stereo_qext_encoder_matches_c(
        mut scenario in scenario::<Float>(),
        level in arch_level(),
        bitrate in 180_000..=1_500_000i32,
    ) {
        scenario.sample_rate = 96000;
        scenario.channels = 2;
        let setup = [EncoderControl::Bitrate(bitrate), EncoderControl::Qext(1)];
        scenario.steps[0].before.splice(0..0, setup.map(EncoderOp::Set));
        parity::set_arch_cap(level);
        run(Float, &scenario)?;
    }
}

fn typed_controls_reject_the_values_c_rejects<A: Reference>(arithmetic: A) {
    let frame = EncoderOp::Encode {
        pcm: Pcm::I16(vec![0; 2 * 960]),
        max_bytes: MAX_PACKET,
    };
    for application in [
        Application::Voip,
        Application::Audio,
        Application::RestrictedLowDelay,
        Application::RestrictedSilk,
        Application::RestrictedCelt,
    ] {
        for channels in [Channels::Mono, Channels::Stereo] {
            // C fixes the application at the first frame.
            for frames in 0..=1 {
                let mut pair = EncoderPair::with_arithmetic(
                    arithmetic,
                    SampleRate::Hz48000,
                    channels,
                    application,
                )
                .expect("both encoders accept the configuration");
                for _ in 0..frames {
                    pair.apply(&frame).expect("matches C");
                }
                for control in CONTROL_PROBES
                    .iter()
                    .flat_map(|&value| encoder_controls(value))
                {
                    if let Err(divergence) = pair.apply(&EncoderOp::Set(control)) {
                        panic!(
                            "{application:?} {channels:?} after {frames} frames, {control:?}: \
                             {divergence:?}"
                        );
                    }
                }
            }
        }
    }
}

fn restricted_silk_stereo_after_long_frames_matches_c<A: Reference>(arithmetic: A) {
    let mut pair = EncoderPair::with_arithmetic(
        arithmetic,
        SampleRate::Hz8000,
        Channels::Stereo,
        Application::RestrictedSilk,
    )
    .expect("valid encoder");
    let mut t = 0;
    for (signal, units, bitrate) in [
        (Signal::Noise { amplitude: 9462 }, 24, 40000),
        (
            Signal::Sine {
                hz: 8945,
                amplitude: 10788,
            },
            4,
            44000,
        ),
        (
            Signal::Sine {
                hz: 8511,
                amplitude: -21091,
            },
            32,
            40000,
        ),
        (
            Signal::Square {
                hz: 1629,
                amplitude: 2888,
            },
            8,
            40000,
        ),
    ] {
        // The input is the coupled stream of a four-channel multistream encoder, where the
        // gain rounding first showed.
        let samples = render(&signal, 8000 / 400 * units, 4, 8000, &mut t)
            .chunks(4)
            .flat_map(|frame| [frame[0], frame[1]])
            .collect();
        for op in [
            EncoderOp::Set(EncoderControl::Bitrate(bitrate)),
            EncoderOp::Encode {
                pcm: Pcm::I16(samples),
                max_bytes: MAX_PACKET,
            },
        ] {
            pair.apply(&op).expect("matches C");
        }
    }
}

fn longer_frames_after_shorter_ones_match_c<A: Reference>(arithmetic: A) {
    let units = [8, 24, 4, 48, 16, 8, 32];
    let formats = [Format::I16, Format::I24(256), Format::F32(1.0)];
    for (sample_rate, channels, application) in [
        (48000, 2, OPUS_APPLICATION_AUDIO),
        (16000, 1, OPUS_APPLICATION_VOIP),
    ] {
        for vbr in [1, 0] {
            let steps = units
                .iter()
                .enumerate()
                .map(|(i, &units)| Step {
                    before: vec![EncoderOp::Set(EncoderControl::Vbr(vbr))],
                    signal: Signal::Noise { amplitude: 6000 },
                    duration: Duration::Units(units),
                    format: formats[i % formats.len()],
                    raw: Vec::new(),
                    max_bytes: MAX_PACKET,
                    repeats: 1,
                })
                .collect();
            let scenario = Scenario {
                sample_rate,
                channels,
                application,
                steps,
            };
            for level in parity::arch_levels() {
                parity::set_arch_cap(level);
                run(arithmetic, &scenario).expect("encoder matches C");
            }
        }
    }

    let mut encoder = Encoder::new(SampleRate::Hz48000, Channels::Stereo, Application::Audio)
        .expect("valid encoder");
    let mut t = 0;
    let mut packet = [0u8; MAX_PACKET as usize];
    let mut ops = Vec::new();
    for (i, &units) in units.iter().enumerate() {
        let pcm = render(
            &Signal::Sine {
                hz: 440,
                amplitude: 9000,
            },
            48000 / 400 * units,
            2,
            48000,
            &mut t,
        );
        let len = encoder.encode(&pcm, &mut packet).expect("encode");
        let format = [SampleFormat::I16, SampleFormat::I24][i % 2];
        ops.push(DecoderOp::Decode {
            packet: packet[..len].to_vec(),
            part: PacketPart::Audio,
            format,
            frame_size: 5760,
        });
        ops.push(DecoderOp::Decode {
            packet: Vec::new(),
            part: PacketPart::Audio,
            format,
            frame_size: (120 * units) as u16,
        });
    }
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair =
            DecoderPair::with_arithmetic(arithmetic, SampleRate::Hz48000, Channels::Stereo)
                .expect("valid decoder");
        for (index, op) in ops.iter().enumerate() {
            pair.apply(op)
                .unwrap_or_else(|d| panic!("decoder op {index}: {d:?}"));
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_after_long_silence_matches_c() {
    let mut pair = EncoderPair::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)
        .expect("valid encoder");
    for control in [
        EncoderControl::PacketLossPerc(20),
        EncoderControl::DredDuration(104),
    ] {
        pair.apply(&EncoderOp::Set(control)).expect("matches C");
    }
    let mut t = 0;
    for frame in 0..80 {
        let signal = if frame < 10 {
            Signal::Sine {
                hz: 440,
                amplitude: 8000,
            }
        } else {
            Signal::Silence
        };
        let pcm = Pcm::I16(render(&signal, 960, 1, 48000, &mut t));
        pair.apply(&EncoderOp::Encode {
            pcm,
            max_bytes: MAX_PACKET,
        })
        .expect("matches C");
    }
}

/// Encodes `steps` with the longest DRED at each arch level and compares the packets with C.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn assert_dred_matches_c(
    sample_rate: i32,
    channels: i32,
    application: i32,
    mode: i32,
    mut steps: Vec<Step>,
) {
    let setup = [
        EncoderControl::ForceMode(mode),
        EncoderControl::Bitrate(128_000),
        EncoderControl::PacketLossPerc(25),
        EncoderControl::DredDuration(104),
    ];
    steps[0].before.splice(0..0, setup.map(EncoderOp::Set));
    let scenario = Scenario {
        sample_rate,
        channels,
        application,
        steps,
    };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        run(Float, &scenario).expect("encoder matches C");
    }
}

/// Returns `count` steps that encode `signal` in frames of `units` times 2.5 ms.
#[cfg(all(feature = "dred", feature = "builtin-weights"))]
fn repeat_frame(signal: &Signal, units: usize, count: usize) -> Vec<Step> {
    let step = Step {
        before: Vec::new(),
        signal: signal.clone(),
        duration: Duration::Units(units),
        format: Format::I16,
        raw: Vec::new(),
        max_bytes: MAX_PACKET,
        repeats: 1,
    };
    vec![step; count]
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_of_loud_input_matches_c() {
    let loud = Signal::Sine {
        hz: 440,
        amplitude: 32000,
    };
    for sample_rate in [8000, 12000, 24000] {
        for channels in [1, 2] {
            assert_dred_matches_c(
                sample_rate,
                channels,
                OPUS_APPLICATION_VOIP,
                OPUS_AUTO,
                repeat_frame(&loud, 8, 6),
            );
        }
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_with_few_latents_matches_c() {
    assert_dred_matches_c(
        48000,
        1,
        OPUS_APPLICATION_VOIP,
        OPUS_AUTO,
        repeat_frame(&TONE, 8, 6),
    );
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_of_long_stereo_frames_matches_c() {
    for units in [16, 24] {
        assert_dred_matches_c(
            16000,
            2,
            OPUS_APPLICATION_VOIP,
            MODE_SILK_ONLY,
            repeat_frame(&TONE, units, 6),
        );
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_after_a_silent_first_frame_matches_c() {
    let mut steps = repeat_frame(&Signal::Silence, 8, 1);
    steps.extend(repeat_frame(&TONE, 8, 4));
    assert_dred_matches_c(48000, 1, OPUS_APPLICATION_VOIP, OPUS_AUTO, steps);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_of_the_oldest_latent_matches_c() {
    let mut steps = repeat_frame(&Signal::Silence, 8, 40);
    steps.extend(repeat_frame(&TONE, 8, 10));
    steps.extend(repeat_frame(&Signal::Silence, 8, 5));
    steps.extend(repeat_frame(&TONE, 24, 1));
    assert_dred_matches_c(48000, 1, OPUS_APPLICATION_AUDIO, MODE_CELT_ONLY, steps);
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_restarted_after_silence_matches_c() {
    for units in [1, 4, 8] {
        let mut steps = repeat_frame(&TONE, 8, 10);
        steps.extend(repeat_frame(&Signal::Silence, 8, 10));
        let duration = |value| vec![EncoderOp::Set(EncoderControl::DredDuration(value))];
        let mut off = repeat_frame(&Signal::Silence, 8, 1);
        off[0].before = duration(0);
        let mut on = repeat_frame(&TONE, units, 10);
        on[0].before = duration(104);
        steps.extend(off);
        steps.extend(on);
        assert_dred_matches_c(48000, 1, OPUS_APPLICATION_VOIP, OPUS_AUTO, steps);
    }
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_after_a_reset_matches_c() {
    for before in [0, 1, 10] {
        let mut steps = repeat_frame(&TONE, 8, before + 10);
        steps[before].before = vec![
            EncoderOp::Reset,
            EncoderOp::Set(EncoderControl::DredDuration(104)),
        ];
        assert_dred_matches_c(48000, 1, OPUS_APPLICATION_VOIP, OPUS_AUTO, steps);
    }
}

fn dtx_packets_match_c<A: Reference>(arithmetic: A) {
    let quiet_noise = Signal::Noise { amplitude: 2 };
    let cases = [
        // SILK's voice detector skips the frames.
        (16000, 1, OPUS_APPLICATION_VOIP, 5, quiet_noise.clone()),
        // The Opus layer skips them, first for SILK and then for CELT frames.
        (16000, 1, OPUS_APPLICATION_VOIP, 5, Signal::Silence),
        (48000, 2, OPUS_APPLICATION_AUDIO, 10, Signal::Silence),
        // The tonality analysis finds no activity.
        (48000, 2, OPUS_APPLICATION_AUDIO, 10, quiet_noise),
    ];
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (sample_rate, channels, application, complexity, quiet) in &cases {
            let tone = Signal::Sine {
                hz: 440,
                amplitude: 8000,
            };
            let step = |signal: &Signal| Step {
                before: Vec::new(),
                signal: signal.clone(),
                duration: Duration::Units(8),
                format: Format::I16,
                raw: Vec::new(),
                max_bytes: MAX_PACKET,
                repeats: 1,
            };
            let mut steps = vec![step(&tone); 10];
            steps.extend(vec![step(quiet); 45]);
            steps.extend(vec![step(&tone); 5]);
            steps[0].before = vec![
                EncoderOp::Set(EncoderControl::Dtx(1)),
                EncoderOp::Set(EncoderControl::Complexity(i32::from(*complexity))),
            ];
            let scenario = Scenario {
                sample_rate: *sample_rate,
                channels: *channels,
                application: *application,
                steps,
            };
            run(arithmetic, &scenario).expect("matches C");
            assert!(
                skipped_frames(&scenario, *complexity) > 10,
                "no DTX in {scenario:?}"
            );
        }
    }
}

/// Counts the packets without audio that an encoder with DTX returns for `scenario`.
fn skipped_frames(scenario: &Scenario, complexity: u8) -> usize {
    let mut encoder = Encoder::new(
        SampleRate::try_from(scenario.sample_rate).expect("valid rate"),
        Channels::try_from(scenario.channels).expect("valid channels"),
        Application::try_from(scenario.application).expect("valid application"),
    )
    .expect("valid encoder");
    encoder.set_dtx(Dtx::Enabled);
    encoder.set_complexity(Complexity::try_from(complexity).expect("valid complexity"));
    let mut packet = [0; MAX_PACKET as usize];
    let encoded = build_encoder_ops(scenario);
    encoded
        .iter()
        .filter(|op| match op {
            EncoderOp::Encode {
                pcm: Pcm::I16(pcm), ..
            } => encoder.encode(pcm.as_slice(), &mut packet) == Ok(1),
            _ => false,
        })
        .count()
}

/// Applies `controls`, encodes 20 ms frames of `signal`, and returns the packets.
fn encode_frames<A: Reference>(
    pair: &mut EncoderPair<A>,
    controls: &[EncoderControl],
    signal: &Signal,
    frames: usize,
    t: &mut u64,
) -> Vec<PacketShape> {
    for &control in controls {
        pair.apply(&EncoderOp::Set(control)).expect("matches C");
    }
    (0..frames)
        .map(|frame| {
            pair.apply(&EncoderOp::Encode {
                pcm: Pcm::I16(render(signal, 960, 1, 48000, t)),
                max_bytes: MAX_PACKET,
            })
            .unwrap_or_else(|d| panic!("{controls:?}, {signal:?}, frame {frame}: {d:?}"));
            PacketShape::parse(pair.last_packet()).expect("valid packet")
        })
        .collect()
}

/// CELT needs more than 500 bits per second, and SILK takes almost all bits of a hybrid frame at
/// low rates.
fn hybrid_rates_without_bits_for_celt_match_c<A: Reference>(arithmetic: A) {
    let noise = Signal::Noise { amplitude: 6000 };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (bitrate, mode) in [
            (4000, Mode::SilkOnly),
            (4800, Mode::SilkOnly),
            (4900, Mode::Hybrid),
        ] {
            let mut pair = EncoderPair::with_arithmetic(
                arithmetic,
                SampleRate::Hz48000,
                Channels::Mono,
                Application::Voip,
            )
            .expect("valid encoder");
            let controls = [
                EncoderControl::Bitrate(bitrate),
                EncoderControl::ForceMode(MODE_SILK_ONLY),
                EncoderControl::Bandwidth(i32::from(Bandwidth::Superwideband)),
            ];
            let packets = encode_frames(&mut pair, &controls, &noise, 20, &mut 0);
            assert!(
                packets.iter().all(|packet| packet.mode == mode),
                "{bitrate}: {packets:?}"
            );
        }
    }
}

/// The encoder starts CELT at once if a last SILK frame has no space for the redundant CELT part.
fn switches_to_celt_without_redundancy_match_c<A: Reference>(arithmetic: A) {
    let voice = Signal::Noise { amplitude: 6000 };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (max_bytes, starts_at_once) in [(42, true), (43, false)] {
            let mut pair = EncoderPair::with_arithmetic(
                arithmetic,
                SampleRate::Hz48000,
                Channels::Mono,
                Application::Audio,
            )
            .expect("valid encoder");
            let mut t = 0;
            for (signal, celt_frames) in [
                (OPUS_SIGNAL_VOICE, 0..0),
                (OPUS_SIGNAL_MUSIC, usize::from(!starts_at_once)..10),
            ] {
                pair.apply(&EncoderOp::Set(EncoderControl::Signal(signal)))
                    .expect("matches C");
                for frame in 0..10 {
                    pair.apply(&EncoderOp::Encode {
                        pcm: Pcm::I16(render(&voice, 960, 1, 48000, &mut t)),
                        max_bytes,
                    })
                    .unwrap_or_else(|d| panic!("{max_bytes}, frame {frame}: {d:?}"));
                    let packet = PacketShape::parse(pair.last_packet()).expect("valid packet");
                    assert_eq!(
                        packet.mode == Mode::CeltOnly,
                        celt_frames.contains(&frame),
                        "{max_bytes}, frame {frame}: {packet:?}"
                    );
                }
            }
        }
    }
}

/// SILK drops the frames of a pause in hybrid mode, so CELT misses them.
fn hybrid_frames_after_a_dtx_pause_match_c<A: Reference>(arithmetic: A) {
    let voice = Signal::Noise { amplitude: 6000 };
    let quiet = Signal::Noise { amplitude: 2 };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = EncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            Channels::Mono,
            Application::Voip,
        )
        .expect("valid encoder");
        let mut t = 0;
        let controls = [
            EncoderControl::Dtx(1),
            // SILK decides on DTX without the tonality analysis.
            EncoderControl::Complexity(5),
            EncoderControl::Bitrate(32000),
            EncoderControl::ForceMode(MODE_SILK_ONLY),
            EncoderControl::Bandwidth(i32::from(Bandwidth::Fullband)),
        ];
        let packets = encode_frames(&mut pair, &controls, &voice, 10, &mut t);
        assert!(packets.iter().all(|packet| packet.mode == Mode::Hybrid));
        for _ in 0..3 {
            let pause = encode_frames(&mut pair, &[], &quiet, 40, &mut t);
            assert!(pause.iter().any(|packet| packet.frame_lens == [0]));
            encode_frames(&mut pair, &[], &voice, 5, &mut t);
        }
    }
}

/// The decoder misses a mode switch in a dropped frame, so the encoder waits until the pause ends.
fn mode_changes_in_a_dtx_pause_match_c<A: Reference>(arithmetic: A) {
    let voice = Signal::Noise { amplitude: 6000 };
    // At this bitrate the encoder codes voice with SILK and music with CELT.
    let types = [OPUS_SIGNAL_VOICE, OPUS_SIGNAL_MUSIC];
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (before, after) in [(types[0], types[1]), (types[1], types[0])] {
            let mut pair = EncoderPair::with_arithmetic(
                arithmetic,
                SampleRate::Hz48000,
                Channels::Mono,
                Application::Voip,
            )
            .expect("valid encoder");
            let mut t = 0;
            let controls = [
                EncoderControl::Dtx(1),
                EncoderControl::Complexity(10),
                EncoderControl::Bitrate(32000),
                EncoderControl::Signal(before),
            ];
            let voiced = encode_frames(&mut pair, &controls, &voice, 10, &mut t);
            encode_frames(&mut pair, &[], &Signal::Silence, 15, &mut t);
            let changed = [EncoderControl::Signal(after)];
            let pause = encode_frames(&mut pair, &changed, &Signal::Silence, 40, &mut t);
            assert!(pause.iter().any(|packet| packet.frame_lens == [0]));
            let resumed = encode_frames(&mut pair, &[], &voice, 10, &mut t);
            let is_celt = |packet: &PacketShape| packet.mode == Mode::CeltOnly;
            let mode = is_celt(&voiced[9]);
            assert!(pause.iter().all(|packet| is_celt(packet) == mode));
            assert_ne!(is_celt(&resumed[9]), mode);
        }
    }
}

/// The decoder misses a bandwidth switch in a dropped frame, so SILK waits until the pause ends.
fn bandwidth_changes_in_a_dtx_pause_match_c<A: Reference>(arithmetic: A) {
    let voice = Signal::Noise { amplitude: 6000 };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = EncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            Channels::Mono,
            Application::Voip,
        )
        .expect("valid encoder");
        let mut t = 0;
        let controls = [
            EncoderControl::Dtx(1),
            EncoderControl::Complexity(10),
            EncoderControl::Bitrate(24000),
            EncoderControl::ForceMode(MODE_SILK_ONLY),
            EncoderControl::Bandwidth(i32::from(Bandwidth::Wideband)),
        ];
        encode_frames(&mut pair, &controls, &voice, 20, &mut t);
        encode_frames(&mut pair, &[], &Signal::Silence, 15, &mut t);
        let narrower = [EncoderControl::Bandwidth(i32::from(Bandwidth::Narrowband))];
        // SILK fades the upper band out for 5 seconds before it is ready to switch.
        let pause = encode_frames(&mut pair, &narrower, &Signal::Silence, 600, &mut t);
        assert!(
            pause
                .iter()
                .all(|packet| packet.bandwidth == Bandwidth::Wideband),
            "{:?}",
            pause
                .iter()
                .map(|packet| packet.bandwidth)
                .collect::<Vec<_>>()
        );
        // SILK switches in breaks that are too short for DTX.
        let switched = (0..20).any(|_| {
            encode_frames(&mut pair, &[], &voice, 15, &mut t);
            encode_frames(&mut pair, &[], &Signal::Silence, 5, &mut t)
                .iter()
                .any(|packet| packet.bandwidth != Bandwidth::Wideband)
        });
        assert!(switched);
    }
}

/// A larger buffer does not raise the size limit of a packet with several frames.
fn long_packets_in_a_large_buffer_match_c<A: Reference>(arithmetic: A) {
    for (sample_rate, channels) in [(48000, 2), (16000, 1)] {
        for vbr in [1, 0] {
            for bitrate in [OPUS_BITRATE_MAX, 64000] {
                let step = |units| Step {
                    before: vec![
                        EncoderOp::Set(EncoderControl::Vbr(vbr)),
                        EncoderOp::Set(EncoderControl::Bitrate(bitrate)),
                    ],
                    signal: Signal::Noise { amplitude: 6000 },
                    duration: Duration::Units(units),
                    format: Format::I16,
                    raw: Vec::new(),
                    max_bytes: u16::MAX,
                    repeats: 1,
                };
                run(
                    arithmetic,
                    &Scenario {
                        sample_rate,
                        channels,
                        application: OPUS_APPLICATION_AUDIO,
                        steps: [48, 16, 32, 8].map(step).to_vec(),
                    },
                )
                .expect("matches C");
            }
        }
    }
}

/// SILK steps between 16, 12 and 8 kHz, and fades the upper band out for 2.5 seconds before each
/// step down.
fn silk_bandwidth_switches_match_c<A: Reference>(arithmetic: A) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = EncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz16000,
            Channels::Mono,
            Application::Voip,
        )
        .expect("valid encoder");
        let mut t = 0;
        for (bitrate, bandwidth) in [
            (24000, Bandwidth::Wideband),
            (6000, Bandwidth::Mediumband),
            (6000, Bandwidth::Narrowband),
            (24000, Bandwidth::Mediumband),
        ] {
            pair.apply(&EncoderOp::Set(EncoderControl::Bitrate(bitrate)))
                .expect("matches C");
            let switched = (0..200).any(|_| {
                // The encoder starts to switch in pauses.
                let amplitude = if t / 320 % 20 < 15 { 6000 } else { 0 };
                let pcm = render(&Signal::Noise { amplitude }, 320, 1, 16000, &mut t);
                pair.apply(&EncoderOp::Encode {
                    pcm: Pcm::I16(pcm),
                    max_bytes: MAX_PACKET,
                })
                .expect("matches C");
                let packet = Packet::parse(pair.last_packet()).expect("valid packet");
                packet.bandwidth() == bandwidth
            });
            assert!(switched, "no {bandwidth:?} at {bitrate} bits per second");
        }
    }
}

/// A side channel that returns within a packet is coded without a scale for the prediction.
fn stereo_that_widens_within_a_packet_matches_c<A: Reference>(arithmetic: A) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (units, bitrate) in [(16, 20000), (24, 20000), (24, 32000)] {
            let mut pair = EncoderPair::with_arithmetic(
                arithmetic,
                SampleRate::Hz16000,
                Channels::Stereo,
                Application::Voip,
            )
            .expect("valid encoder");
            for control in [
                EncoderControl::Bitrate(bitrate),
                EncoderControl::ForceMode(MODE_SILK_ONLY),
                EncoderControl::ForceChannels(2),
            ] {
                pair.apply(&EncoderOp::Set(control)).expect("matches C");
            }
            let mut t = 0;
            for _ in 0..40 {
                let mut pcm = render(
                    &Signal::Noise { amplitude: 6000 },
                    16000 / 400 * units,
                    2,
                    16000,
                    &mut t,
                );
                let start = t as usize - pcm.len() / 2;
                for (i, frame) in pcm.chunks_exact_mut(2).enumerate() {
                    // Both channels are equal for 220 of every 440 ms.
                    if ((start + i) / 3520).is_multiple_of(2) {
                        frame[1] = frame[0];
                    }
                }
                pair.apply(&EncoderOp::Encode {
                    pcm: Pcm::I16(pcm),
                    max_bytes: MAX_PACKET,
                })
                .expect("matches C");
            }
        }
    }
}

/// The first mono frame also drops to 8 kHz, while the resampler of the right channel stays at 16.
fn stereo_that_turns_mono_at_a_lower_rate_matches_c<A: Reference>(arithmetic: A) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut pair = EncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            Channels::Stereo,
            Application::Voip,
        )
        .expect("valid encoder");
        for control in [
            EncoderControl::ForceMode(MODE_SILK_ONLY),
            EncoderControl::Bandwidth(OPUS_BANDWIDTH_WIDEBAND),
            EncoderControl::ForceChannels(2),
        ] {
            pair.apply(&EncoderOp::Set(control)).expect("matches C");
        }
        let mut t = 0;
        let mut encode = |pair: &mut EncoderPair<A>, max_bytes| {
            let pcm = render(&Signal::Noise { amplitude: 6000 }, 960, 2, 48000, &mut t);
            pair.apply(&EncoderOp::Encode {
                pcm: Pcm::I16(pcm),
                max_bytes,
            })
            .expect("matches C");
            let packet = Packet::parse(pair.last_packet()).expect("valid packet");
            (packet.channels(), packet.bandwidth())
        };
        for _ in 0..5 {
            encode(&mut pair, MAX_PACKET);
        }
        pair.apply(&EncoderOp::Set(EncoderControl::ForceChannels(1)))
            .expect("matches C");
        let fade = encode(&mut pair, MAX_PACKET);
        assert_eq!(fade, (Channels::Stereo, Bandwidth::Wideband));
        let first_mono = encode(&mut pair, 17);
        assert_eq!(first_mono, (Channels::Mono, Bandwidth::Narrowband));
        for _ in 0..5 {
            encode(&mut pair, MAX_PACKET);
        }
    }
}

/// SILK switches between one and two channels only for stereo input, before and after a reset.
fn forced_channels_and_resets_match_c<A: Reference>(arithmetic: A) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for mode in [MODE_SILK_ONLY, MODE_HYBRID] {
            for channels in [Channels::Mono, Channels::Stereo] {
                let mut pair = EncoderPair::with_arithmetic(
                    arithmetic,
                    SampleRate::Hz48000,
                    channels,
                    Application::Voip,
                )
                .expect("valid encoder");
                pair.apply(&EncoderOp::Set(EncoderControl::ForceMode(mode)))
                    .expect("matches C");
                let mut t = 0;
                let mut coded = Vec::new();
                for (forced, reset) in [(2, false), (1, false), (2, false), (1, true), (2, false)] {
                    pair.apply(&EncoderOp::Set(EncoderControl::ForceChannels(forced)))
                        .expect("matches C");
                    for _ in 0..4 {
                        let signal = Signal::Noise { amplitude: 6000 };
                        let pcm = render(&signal, 960, channels as usize, 48000, &mut t);
                        pair.apply(&EncoderOp::Encode {
                            pcm: Pcm::I16(pcm),
                            max_bytes: MAX_PACKET,
                        })
                        .expect("matches C");
                    }
                    let packet = Packet::parse(pair.last_packet()).expect("valid packet");
                    coded.push(packet.channels());
                    if reset {
                        pair.apply(&EncoderOp::Reset).expect("matches C");
                    }
                }
                let mono = Channels::Mono;
                assert_eq!(coded, [channels, mono, channels, mono, channels]);
            }
        }
    }
}

/// The encoder codes silence for a frame far above full scale or with a NaN, and recovers.
fn unusable_float_input_matches_c<A: Reference>(arithmetic: A) {
    let tone = Signal::Sine {
        hz: 440,
        amplitude: 8000,
    };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (application, channels) in [
            (Application::Voip, Channels::Mono),
            (Application::Audio, Channels::Stereo),
            (Application::RestrictedLowDelay, Channels::Stereo),
        ] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e6, -1e30] {
                let mut pair = EncoderPair::with_arithmetic(
                    arithmetic,
                    SampleRate::Hz48000,
                    channels,
                    application,
                )
                .expect("valid encoder");
                let mut t = 0;
                for frame in 0..12 {
                    let samples = render(&tone, 960, channels as usize, 48000, &mut t);
                    let mut samples: Vec<f32> =
                        samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
                    if frame % 6 == 3 {
                        samples[501] = bad;
                    }
                    pair.apply(&EncoderOp::Encode {
                        pcm: Pcm::F32(samples),
                        max_bytes: MAX_PACKET,
                    })
                    .unwrap_or_else(|d| panic!("{application:?}, {bad}, frame {frame}: {d:?}"));
                }
            }
        }
    }
}

/// The offset that the high-pass filter keeps from the ramp makes even quiet frames too loud.
fn input_after_a_ramp_far_above_full_scale_matches_c<A: Reference>(arithmetic: A) {
    let tone = Signal::Sine {
        hz: 440,
        amplitude: 8000,
    };
    let ramp: Vec<f32> = (0..200 * 960).map(|i| i as f32 * 0.3).collect();
    let formats: [fn(&[i16]) -> Pcm; 3] = [
        |pcm| Pcm::I16(pcm.to_vec()),
        |pcm| Pcm::I24(pcm.iter().map(|&s| i32::from(s) << 8).collect()),
        |pcm| Pcm::F32(pcm.iter().map(|&s| f32::from(s) / 32768.0).collect()),
    ];
    for format in formats {
        let mut pair = EncoderPair::with_arithmetic(
            arithmetic,
            SampleRate::Hz48000,
            Channels::Mono,
            Application::Audio,
        )
        .expect("valid encoder");
        let mut t = 0;
        let quiet = (0..10).map(|_| format(&render(&tone, 960, 1, 48000, &mut t)));
        let frames = ramp.chunks(960).map(|pcm| Pcm::F32(pcm.to_vec()));
        for (frame, pcm) in frames.chain(quiet).enumerate() {
            pair.apply(&EncoderOp::Encode {
                pcm,
                max_bytes: MAX_PACKET,
            })
            .unwrap_or_else(|d| panic!("frame {frame}: {d:?}"));
        }
    }
}

/// The AVX2 tier must round the residual of these tones, close to `i32::MAX`, without overflow.
fn silk_quantizer_rounds_at_the_integer_limit_as_c_does<A: Reference>(arithmetic: A) {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        for (hz, amplitude) in [(706, 22534), (879, 7722), (917, 4409), (986, 13253)] {
            let scenario = Scenario {
                sample_rate: 8000,
                channels: 2,
                application: OPUS_APPLICATION_RESTRICTED_SILK,
                steps: vec![Step {
                    before: vec![
                        EncoderOp::Set(EncoderControl::Vbr(0)),
                        EncoderOp::Set(EncoderControl::Bitrate(OPUS_BITRATE_MAX)),
                    ],
                    signal: Signal::Sine { hz, amplitude },
                    duration: Duration::Units(40),
                    format: Format::I16,
                    raw: Vec::new(),
                    max_bytes: MAX_PACKET,
                    repeats: 1,
                }],
            };
            run(arithmetic, &scenario).unwrap_or_else(|e| panic!("{hz} Hz at level {level}: {e}"));
        }
    }
}

/// Each frame after the first one is silent except for a click in its second half.
fn late_clicks_in_stereo_coded_as_mono_match_c<A: Reference>(arithmetic: A) {
    let step = Step {
        before: vec![EncoderOp::Set(EncoderControl::ForceChannels(1))],
        signal: Signal::Impulses {
            period: 900,
            amplitude: 200,
        },
        duration: Duration::Units(8),
        format: Format::I16,
        raw: Vec::new(),
        max_bytes: MAX_PACKET,
        repeats: 1,
    };
    let scenario = Scenario {
        sample_rate: 48000,
        channels: 2,
        application: OPUS_APPLICATION_RESTRICTED_LOWDELAY,
        steps: vec![step; 6],
    };
    run(arithmetic, &scenario).expect("matches C");
}

/// The packet lengths of these tones depend on the last bit of the CELT noise floor.
fn celt_rate_at_the_noise_floor_matches_c<A: Reference>(arithmetic: A) {
    for (amplitude, hz) in [(13, 13_700), (81, 11_320), (225, 14_160), (341, 15_420)] {
        let scenario = Scenario {
            sample_rate: 48000,
            channels: 1,
            application: OPUS_APPLICATION_RESTRICTED_CELT,
            steps: vec![Step {
                before: vec![
                    EncoderOp::Set(EncoderControl::Bitrate(256_000)),
                    EncoderOp::Set(EncoderControl::VbrConstraint(0)),
                ],
                signal: Signal::Sine { hz, amplitude },
                duration: Duration::Units(8),
                format: Format::I16,
                raw: Vec::new(),
                max_bytes: MAX_PACKET,
                repeats: 1,
            }],
        };
        for level in parity::arch_levels() {
            parity::set_arch_cap(level);
            run(arithmetic, &scenario).expect("matches C");
        }
    }
}

#[cfg(feature = "qext")]
#[test]
fn stereo_qext_at_96_khz_matches_c() {
    const FRAME_SIZE: u16 = 1920;
    let noise = Signal::Noise {
        amplitude: i16::MAX,
    };
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        let mut encoders =
            EncoderPair::new(SampleRate::Hz96000, Channels::Stereo, Application::Audio)
                .expect("valid encoder");
        let mut decoders =
            DecoderPair::new(SampleRate::Hz96000, Channels::Stereo).expect("valid decoder");
        for control in [
            EncoderControl::Bitrate(256_000),
            EncoderControl::Complexity(10),
            EncoderControl::Qext(1),
        ] {
            encoders.apply(&EncoderOp::Set(control)).expect("matches C");
        }
        let mut t = 0;
        for _ in 0..4 {
            let pcm = Pcm::I16(render(&noise, FRAME_SIZE.into(), 2, 96000, &mut t));
            encoders
                .apply(&EncoderOp::Encode {
                    pcm,
                    max_bytes: MAX_PACKET,
                })
                .expect("matches C");
            let packet = encoders.last_packet().to_vec();
            let padding = Packet::parse(&packet).expect("valid packet").padding();
            assert!(!padding.is_empty(), "no QEXT in the packet");
            decoders
                .apply(&DecoderOp::Decode {
                    packet,
                    part: PacketPart::Audio,
                    format: SampleFormat::I16,
                    frame_size: FRAME_SIZE,
                })
                .expect("matches C");
        }
    }
}

/// The VBR state settles after 970 frames, and the reservoir of constrained VBR fills and empties
/// with the signal.
fn long_vbr_streams_match_c<A: Reference>(arithmetic: A) {
    let signals = [
        Signal::Noise { amplitude: 9000 },
        Signal::Voice {
            hz: 140,
            amplitude: 20000,
        },
        Signal::Silence,
        Signal::Impulses {
            period: 700,
            amplitude: 30000,
        },
        Signal::Noise { amplitude: 3 },
        Signal::Sine {
            hz: 7000,
            amplitude: 32767,
        },
    ];
    for (constraint, bitrate, units) in [(1, 64000, 1), (0, 24000, 2), (1, 6000, 8)] {
        let setup = [
            EncoderControl::ForceMode(MODE_CELT_ONLY),
            EncoderControl::VbrConstraint(constraint),
            EncoderControl::Bitrate(bitrate),
        ];
        let step = |(index, signal): (usize, &Signal)| Step {
            before: if index == 0 {
                setup.map(EncoderOp::Set).to_vec()
            } else {
                Vec::new()
            },
            signal: signal.clone(),
            duration: Duration::Units(units),
            format: Format::I16,
            raw: Vec::new(),
            max_bytes: MAX_PACKET,
            repeats: 30,
        };
        run(
            arithmetic,
            &Scenario {
                sample_rate: 48000,
                channels: 2,
                application: OPUS_APPLICATION_AUDIO,
                steps: signals
                    .iter()
                    .cycle()
                    .take(36)
                    .enumerate()
                    .map(step)
                    .collect(),
            },
        )
        .expect("matches C");
    }
}

arithmetic_tests! {
    encoder_matches_c,
    typed_controls_reject_the_values_c_rejects,
    restricted_silk_stereo_after_long_frames_matches_c,
    longer_frames_after_shorter_ones_match_c,
    dtx_packets_match_c,
    hybrid_rates_without_bits_for_celt_match_c,
    switches_to_celt_without_redundancy_match_c,
    hybrid_frames_after_a_dtx_pause_match_c,
    mode_changes_in_a_dtx_pause_match_c,
    bandwidth_changes_in_a_dtx_pause_match_c,
    long_packets_in_a_large_buffer_match_c,
    silk_bandwidth_switches_match_c,
    stereo_that_widens_within_a_packet_matches_c,
    stereo_that_turns_mono_at_a_lower_rate_matches_c,
    forced_channels_and_resets_match_c,
    unusable_float_input_matches_c,
    input_after_a_ramp_far_above_full_scale_matches_c,
    silk_quantizer_rounds_at_the_integer_limit_as_c_does,
    late_clicks_in_stereo_coded_as_mono_match_c,
    celt_rate_at_the_noise_floor_matches_c,
    long_vbr_streams_match_c,
}
