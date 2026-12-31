//! Test signals for encoders.

use std::f64::consts::TAU;

use opurs_tools::parity::Pcm;
use proptest::{prelude::*, sample::Index};

/// A test signal the encoder compresses.
#[derive(Clone, Debug)]
pub(crate) enum Signal {
    Silence,
    Sine {
        hz: u16,
        amplitude: i16,
    },
    Square {
        hz: u16,
        amplitude: i16,
    },
    Noise {
        amplitude: i16,
    },
    Impulses {
        period: u16,
        amplitude: i16,
    },
    /// Harmonics of a pitch with vibrato, on for 60 ms and off for 40 ms, like syllables.
    Voice {
        hz: u16,
        amplitude: i16,
    },
}

impl Signal {
    /// Lowers the level by `decibels`.
    pub(crate) fn attenuate(&mut self, decibels: f32) {
        if let Self::Sine { amplitude, .. }
        | Self::Square { amplitude, .. }
        | Self::Noise { amplitude }
        | Self::Impulses { amplitude, .. }
        | Self::Voice { amplitude, .. } = self
        {
            *amplitude = (f32::from(*amplitude) * 10f32.powf(-decibels / 20.0)) as i16;
        }
    }
}

/// A sample format of the encode API.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Format {
    I16,
    /// 16-bit samples times the given factor, at most 65536. A factor of 256 gives 24-bit samples.
    I24(i32),
    /// Samples from -1 to 1 times the given factor.
    F32(f32),
}

/// Generates a sample format, with samples of any size in a part of the 24-bit and float input.
pub(crate) fn format() -> impl Strategy<Value = Format> {
    prop_oneof![
        3 => Just(Format::I16),
        2 => Just(Format::I24(256)),
        1 => (1..=65536i32).prop_map(Format::I24),
        2 => prop_oneof![Just(1.0f32), Just(4.0f32)].prop_map(Format::F32),
        // From subnormal samples to those near `f32::MAX`.
        1 => (-149..=127i32).prop_map(|exponent| Format::F32(2f64.powi(exponent) as f32)),
    ]
}

/// Generates the bits of samples and the places where they replace the samples of a signal.
///
/// Most frames have none.
pub(crate) fn raw_samples() -> impl Strategy<Value = Vec<(Index, u32)>> {
    let bits = prop_oneof![
        any::<u32>(),
        prop::sample::select(vec![
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -0.0,
        ])
        .prop_map(f32::to_bits),
        // C clears a frame whose energy reaches 1e9, which a sample of 2^15 does.
        (-24..=16i32, any::<bool>()).prop_map(|(exponent, is_negative)| {
            let sample = 2f32.powi(exponent);
            (if is_negative { -sample } else { sample }).to_bits()
        }),
    ];
    prop_oneof![
        4 => Just(Vec::new()),
        1 => prop::collection::vec((any::<Index>(), bits), 1..=8),
    ]
}

/// Converts 16-bit samples to `format`, and puts the samples of `raw` over them.
pub(crate) fn convert(samples: Vec<i16>, format: Format, raw: &[(Index, u32)]) -> Pcm {
    let mut pcm = match format {
        Format::I16 => Pcm::I16(samples),
        Format::I24(factor) => {
            Pcm::I24(samples.into_iter().map(|s| i32::from(s) * factor).collect())
        }
        Format::F32(factor) => Pcm::F32(
            samples
                .into_iter()
                .map(|s| f32::from(s) / 32768.0 * factor)
                .collect(),
        ),
    };
    if !pcm.is_empty() {
        for (index, bits) in raw {
            pcm.set_bits(index.index(pcm.len()), *bits);
        }
    }
    pcm
}

/// Generates how often an encoder codes a frame, with a part of the frames often enough for DTX.
pub(crate) fn repeats() -> impl Strategy<Value = usize> {
    prop_oneof![12 => Just(1), 1 => 2..=40usize]
}

/// Generates a test signal.
pub(crate) fn signal() -> impl Strategy<Value = Signal> {
    prop_oneof![
        Just(Signal::Silence),
        // The limits of the encoder for low tones lie at 47 and 198 Hz.
        (prop_oneof![20..300u16, 20..20_000u16], any::<i16>())
            .prop_map(|(hz, amplitude)| Signal::Sine { hz, amplitude }),
        (20..5_000u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Square { hz, amplitude }),
        any::<i16>().prop_map(|amplitude| Signal::Noise { amplitude }),
        (1..2_000u16, any::<i16>())
            .prop_map(|(period, amplitude)| Signal::Impulses { period, amplitude }),
        (60..450u16, any::<i16>()).prop_map(|(hz, amplitude)| Signal::Voice { hz, amplitude }),
    ]
}

/// Renders one frame of interleaved PCM, advancing the sample clock `t`.
pub(crate) fn render(
    signal: &Signal,
    frame_size: usize,
    channels: usize,
    rate: i32,
    t: &mut u64,
) -> Vec<i16> {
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
                Signal::Voice { hz, amplitude } => {
                    let is_voiced = *t * 100 / rate as u64 % 10 < 6;
                    let pitch = f64::from(hz) * hz_scale * phase + 0.8 * (TAU * 5.0 * phase).sin();
                    // The harmonics fall by 1/k, with a peak at the fifth, like the resonance of a vowel.
                    let wave: f64 = (1..=8)
                        .map(|k| {
                            let weight = if k == 5 { 0.6 } else { 0.4 / f64::from(k) };
                            weight * (TAU * f64::from(k) * pitch).sin()
                        })
                        .sum();
                    if is_voiced {
                        f64::from(amplitude) * wave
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
