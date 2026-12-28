//! Compares opurs with C encoding fuzzer-chosen signals under fuzzer-chosen controls.
//!
//! The input feeds an `arbitrary::Unstructured`: the arch level, rate, channels, application and a
//! pause come first, then up to `MAX_OPS` controls, resets and encodes.
//!
//! `scripts/make_fuzz_seeds.py` writes seeds in this format.
#![no_main]

use std::f64::consts::TAU;

use libfuzzer_sys::{
    arbitrary::{Result, Unstructured},
    fuzz_target,
};
use libopus_sys::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_CELT, OPUS_APPLICATION_RESTRICTED_LOWDELAY,
    OPUS_APPLICATION_RESTRICTED_SILK, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BITRATE_MAX,
    OPUS_FRAMESIZE_120_MS, OPUS_FRAMESIZE_ARG, OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE,
};
use opurs::{Application, Channels, SampleRate};
use opurs_tools::parity::{self, EncoderControl, EncoderOp, EncoderPair, Pcm};

const SAMPLE_RATES: [SampleRate; 6] = [
    SampleRate::Hz8000,
    SampleRate::Hz12000,
    SampleRate::Hz16000,
    SampleRate::Hz24000,
    SampleRate::Hz48000,
    SampleRate::Hz96000,
];
const APPLICATIONS: [Application; 5] = [
    Application::Voip,
    Application::Audio,
    Application::RestrictedLowDelay,
    Application::RestrictedSilk,
    Application::RestrictedCelt,
];
/// Valid frame durations, in units of 2.5 ms.
const FRAME_UNITS: [usize; 9] = [1, 2, 4, 8, 16, 24, 32, 40, 48];
const MAX_OPS: usize = 24;
/// The length of a pause in units of 2.5 ms. DTX starts after 80 of them.
const PAUSE_UNITS: usize = 120;
/// The most samples of a frame with raw bits from the input.
const MAX_RAW_SAMPLES: usize = 8;
/// Bytes of the largest output buffer.
const MAX_PACKET: u16 = 4000;
/// The highest control kind `control` draws, one more with DRED.
const CONTROL_KINDS: u8 = if cfg!(feature = "dnn") { 18 } else { 17 };

fuzz_target!(|data: &[u8]| {
    // `run` returns an error only when the input runs out.
    let _ = run(data);
});

fn run(data: &[u8]) -> Result<()> {
    let u = &mut Unstructured::new(data);
    let levels = parity::arch_levels();
    parity::set_arch_cap(*u.choose(&levels)?);
    let sample_rate = *u.choose(&SAMPLE_RATES)?;
    let channels = if u.arbitrary()? {
        Channels::Stereo
    } else {
        Channels::Mono
    };
    let application = *u.choose(&APPLICATIONS)?;
    let mut pair = EncoderPair::new(sample_rate, channels, application)
        .unwrap_or_else(|divergence| panic!("encoder creation diverged: {divergence:?}"));
    let mut signal = Signal {
        rate: i32::from(sample_rate),
        channels: if channels == Channels::Stereo { 2 } else { 1 },
        clock: 0,
    };
    let pause_at = u.int_in_range(0..=7)?;
    let pause_frame = *u.choose(&FRAME_UNITS[2..])?;
    // A checksum decides, because the fuzzer favors inputs with a pause and would set a byte of its
    // own in most of them.
    let has_pause = data.iter().fold(0u8, |sum, &byte| sum.wrapping_add(byte)) % 10 == 0;
    if has_pause {
        apply(&mut pair, &EncoderOp::Set(EncoderControl::Dtx(1)));
    }
    for op in 0..MAX_OPS {
        if has_pause && op == pause_at {
            let silence = vec![0; signal.frame_size(pause_frame) * signal.channels];
            let encode = EncoderOp::Encode {
                pcm: Pcm::I16(silence),
                max_bytes: MAX_PACKET,
            };
            for _ in 0..PAUSE_UNITS.div_ceil(pause_frame) {
                apply(&mut pair, &encode);
            }
        }
        if u.is_empty() {
            break;
        }
        match u.int_in_range(0..=9)? {
            0..=2 => apply(&mut pair, &EncoderOp::Set(draw_control(u)?)),
            3 => apply(&mut pair, &EncoderOp::Reset),
            _ => {
                let encode = signal.next_encode(u)?;
                apply(&mut pair, &encode);
            }
        }
    }
    Ok(())
}

fn apply(pair: &mut EncoderPair, op: &EncoderOp) {
    if let Err(divergence) = pair.apply(op) {
        panic!("{} diverged: {divergence:?}", summarize(op));
    }
}

fn draw_control(u: &mut Unstructured<'_>) -> Result<EncoderControl> {
    let control = match u.int_in_range(0..=CONTROL_KINDS)? {
        0 => EncoderControl::Bitrate(match u.int_in_range(0..=4)? {
            0 => OPUS_AUTO,
            1 => OPUS_BITRATE_MAX,
            2 => u.int_in_range(-10..=0)?,
            3 => u.int_in_range(500..=2_000_000)?,
            _ => u.int_in_range(1..=i32::MAX)?,
        }),
        1 => EncoderControl::Complexity(u.int_in_range(-1..=11)?),
        2 => EncoderControl::Vbr(draw_flag(u)?),
        3 => EncoderControl::VbrConstraint(draw_flag(u)?),
        4 => EncoderControl::InbandFec(u.int_in_range(-1..=3)?),
        5 => EncoderControl::PacketLossPerc(u.int_in_range(-1..=101)?),
        6 => EncoderControl::Dtx(draw_flag(u)?),
        7 => EncoderControl::Application(*u.choose(&[
            OPUS_APPLICATION_VOIP,
            OPUS_APPLICATION_AUDIO,
            OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            OPUS_APPLICATION_RESTRICTED_SILK,
            OPUS_APPLICATION_RESTRICTED_CELT,
            0,
        ])?),
        8 => EncoderControl::Signal(*u.choose(&[
            OPUS_AUTO,
            OPUS_SIGNAL_VOICE,
            OPUS_SIGNAL_MUSIC,
            0,
        ])?),
        9 => EncoderControl::Bandwidth(if u.arbitrary()? {
            OPUS_AUTO
        } else {
            u.int_in_range(1100..=1106)?
        }),
        10 => EncoderControl::MaxBandwidth(u.int_in_range(1100..=1106)?),
        11 => EncoderControl::ForceChannels(if u.arbitrary()? {
            OPUS_AUTO
        } else {
            u.int_in_range(-1..=3)?
        }),
        12 => EncoderControl::LsbDepth(u.int_in_range(7..=25)?),
        13 => EncoderControl::ExpertFrameDuration(
            u.int_in_range(OPUS_FRAMESIZE_ARG - 1..=OPUS_FRAMESIZE_120_MS + 1)?,
        ),
        14 => EncoderControl::PredictionDisabled(draw_flag(u)?),
        15 => EncoderControl::PhaseInversionDisabled(draw_flag(u)?),
        16 => EncoderControl::ForceMode(*u.choose(&[
            OPUS_AUTO,
            MODE_SILK_ONLY,
            MODE_HYBRID,
            MODE_CELT_ONLY,
            999,
        ])?),
        #[cfg(feature = "dnn")]
        17 => EncoderControl::DredDuration(u.int_in_range(-1..=105)?),
        _ => EncoderControl::Qext(draw_flag(u)?),
    };
    Ok(control)
}

/// Returns a 0/1 control value, or one of the invalid values next to them.
fn draw_flag(u: &mut Unstructured<'_>) -> Result<i32> {
    u.int_in_range(-1..=2)
}

/// The test signal both encoders receive.
struct Signal {
    rate: i32,
    channels: usize,
    /// The samples per channel rendered so far.
    clock: u64,
}

impl Signal {
    /// Returns the samples per channel of `units` times 2.5 ms.
    fn frame_size(&self, units: usize) -> usize {
        usize::try_from(self.rate / 400).unwrap_or(0) * units
    }

    /// Returns an encode of the next frame, at a fuzzer-chosen duration, format and buffer size.
    fn next_encode(&mut self, u: &mut Unstructured<'_>) -> Result<EncoderOp> {
        let frame_size = if u.ratio(1, 9)? {
            usize::from(u.int_in_range(0..=6_000u16)?)
        } else {
            self.frame_size(*u.choose(&FRAME_UNITS)?)
        };
        let samples = self.render(u, frame_size)?;
        let mut pcm = match u.int_in_range(0..=5)? {
            0 => Pcm::I16(samples),
            1 => Pcm::I24(to_int(samples, 256)),
            2 => Pcm::F32(to_float(samples, 1.0)),
            // Floats past full scale overdrive the input.
            3 => Pcm::F32(to_float(samples, 4.0)),
            // 65536 makes integers of 32 bits from those of 16.
            4 => Pcm::I24(to_int(samples, u.int_in_range(1..=65536)?)),
            // From subnormal samples to those near `f32::MAX`.
            _ => {
                let exponent = u.int_in_range(-149..=127)?;
                Pcm::F32(to_float(samples, 2f64.powi(exponent) as f32))
            }
        };
        if !pcm.is_empty() && u.ratio(1, 6)? {
            for _ in 0..u.int_in_range(1..=MAX_RAW_SAMPLES)? {
                let index = u.choose_index(pcm.len())?;
                pcm.set_bits(index, u.arbitrary()?);
            }
        }
        let max_bytes = if u.ratio(1, 7)? {
            u.int_in_range(0..=200)?
        } else {
            MAX_PACKET
        };
        Ok(EncoderOp::Encode { pcm, max_bytes })
    }

    /// Renders `frame_size` samples per channel of silence, a sine, noise or raw input bytes.
    fn render(&mut self, u: &mut Unstructured<'_>, frame_size: usize) -> Result<Vec<i16>> {
        let len = frame_size * self.channels;
        let samples = match u.int_in_range(0..=3)? {
            0 => vec![0; len],
            1 => {
                let hz = f64::from(u.int_in_range(20..=20_000u16)?);
                let amplitude = f64::from(u.arbitrary::<i16>()?);
                (0..len)
                    .map(|i| {
                        let t = (self.clock + (i / self.channels) as u64) as f64;
                        let hz = hz * (1.0 + 0.5 * (i % self.channels) as f64);
                        (amplitude * (TAU * hz * t / f64::from(self.rate)).sin()) as i16
                    })
                    .collect()
            }
            2 => {
                let amplitude = i32::from(u.arbitrary::<i16>()?);
                let mut state = u.arbitrary::<u32>()? | 1;
                (0..len)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let noise = i32::from(state as u16 as i16);
                        (noise * amplitude / 32768) as i16
                    })
                    .collect()
            }
            _ => {
                let bytes = u.bytes(u.len().min(len * 2))?;
                let raw: Vec<i16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i16::from_le_bytes(pair))
                    .collect();
                if raw.is_empty() {
                    vec![0; len]
                } else {
                    raw.into_iter().cycle().take(len).collect()
                }
            }
        };
        self.clock += frame_size as u64;
        Ok(samples)
    }
}

fn to_int(samples: Vec<i16>, factor: i32) -> Vec<i32> {
    samples.into_iter().map(|s| i32::from(s) * factor).collect()
}

fn to_float(samples: Vec<i16>, scale: f32) -> Vec<f32> {
    samples
        .into_iter()
        .map(|s| f32::from(s) / 32768.0 * scale)
        .collect()
}

/// Describes `op` for a failure message, with an encode's sample count in place of its samples.
fn summarize(op: &EncoderOp) -> String {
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
        op => format!("{op:?}"),
    }
}
